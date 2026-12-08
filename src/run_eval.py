"""Run the classifier over a golden dataset, score it, and decide pass or fail.

Usage (from the repository root):
  python src/run_eval.py --mode mock                          # offline, free, deterministic
  python src/run_eval.py --mode ollama                        # real LLM (llama3.2:3b, prompt v2)
  python src/run_eval.py --mode ollama --model qwen2.5:3b     # another local model
  python src/run_eval.py --mode ollama --prompt v1            # the original prompt
  python src/run_eval.py --dataset expanded --split test      # the 100-ticket set, held-out split
  python src/run_eval.py --mode mock --mock-variant broken-billing   # controlled regression demo
  python src/run_eval.py --mode mock --update-baseline        # accept the current score as the baseline

Exit codes:
  0  PASS   (both gates hold)
  1  FAIL   (a gate failed, or a baseline update was refused)
  2  ERROR  (the evaluation could not run: Ollama down, model missing, invalid dataset, ...)
"""

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

from classifier import (
    DEFAULT_TIMEOUT, LABELS, MOCK_VARIANTS, SEED, TEMPERATURE, check_ollama,
    classify_mock, classify_ollama_detailed, resolve_host, resolve_model,
)
from dataset import (
    DATASETS, ROOT, dataset_id, load_dataset, resolve_dataset, rows_sha256, select_split,
    read_jsonl, validate_rows,
)
from prompts import PRODUCTION_PROMPT_VERSION, PROMPTS, prompt_sha256

DATASET = DATASETS["golden"]
BASELINE = ROOT / "baseline.json"
RESULTS_DIR = ROOT / "results"
HISTORY_FILE = "history.jsonl"

# Gate 1: the feature must be at least this accurate, full stop.
MIN_ACCURACY = 0.80
# Gate 2: accuracy may not fall more than this below the accepted baseline.
# On 30 tickets one ticket is 0.033: one flip is tolerated, two fail.
MAX_DROP = 0.05
# Comparisons use unrounded accuracy. This tolerance only absorbs float error
# (0.90 - 0.05 == 0.8500000000000001), so exact boundaries behave as written.
TOLERANCE = 1e-9

EXIT_PASS, EXIT_FAIL, EXIT_ERROR = 0, 1, 2
# Stop a real-model run early if the server is clearly gone.
MAX_CONSECUTIVE_INFRA_ERRORS = 3

__all__ = ["score", "check_gates", "load_dataset", "evaluate_gates", "run_evaluation", "main"]


# ---------------------------------------------------------------- scoring

def score(rows):
    """rows: list of dicts with 'expected' and 'predicted' (and optionally 'status',
    'latency_ms'). Returns unrounded metrics."""
    if not rows:
        raise ValueError("cannot score an empty dataset")
    total = len(rows)
    correct = sum(r["predicted"] == r["expected"] for r in rows)
    recall, precision = {}, {}
    for label in LABELS:
        of_label = [r for r in rows if r["expected"] == label]
        recall[label] = sum(r["predicted"] == label for r in of_label) / len(of_label) if of_label else None
        predicted_as = [r for r in rows if r["predicted"] == label]
        precision[label] = (sum(r["expected"] == label for r in predicted_as) / len(predicted_as)
                            if predicted_as else None)
    columns = LABELS + ["invalid"]
    matrix = {e: {c: 0 for c in columns} for e in LABELS}
    for r in rows:
        if r["expected"] in matrix:
            matrix[r["expected"]][r["predicted"] if r["predicted"] in LABELS else "invalid"] += 1
    infra = sum(r.get("status") == "infra_error" for r in rows)
    invalid = sum(r["predicted"] not in LABELS and r.get("status") != "infra_error" for r in rows)
    return {
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": correct / total,
        "recall_per_label": recall,
        "precision_per_label": precision,
        "confusion_matrix": {"rows": LABELS, "columns": columns, "matrix": matrix},
        "invalid_responses": invalid,
        "infra_errors": infra,
    }


def latency_stats(rows, total_runtime_s):
    values = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    if not values:
        return {"avg_ms": None, "median_ms": None, "p95_ms": None, "max_ms": None,
                "total_runtime_s": total_runtime_s}
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return {
        "avg_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p95_ms": p95,
        "max_ms": ordered[-1],
        "total_runtime_s": total_runtime_s,
    }


# ---------------------------------------------------------------- gates

def check_gates(accuracy, baseline_accuracy, min_accuracy=MIN_ACCURACY, max_drop=MAX_DROP):
    """Returns a list of failure messages. Empty list means PASS. Uses unrounded values."""
    failures = []
    if accuracy < min_accuracy - TOLERANCE:
        failures.append(f"accuracy {accuracy:.3f} is below the minimum {min_accuracy:.2f}")
    if baseline_accuracy is not None and accuracy < baseline_accuracy - max_drop - TOLERANCE:
        failures.append(
            f"accuracy {accuracy:.3f} dropped more than {max_drop:.2f} "
            f"below the baseline {baseline_accuracy:.3f}"
        )
    return failures


def evaluate_gates(accuracy, baseline_record, dataset_sha=None,
                   min_accuracy=MIN_ACCURACY, max_drop=MAX_DROP):
    """Structured gate report. baseline_record may be None (no accepted baseline yet)."""
    baseline_acc = baseline_record["accuracy"] if baseline_record else None
    failures = check_gates(accuracy, baseline_acc, min_accuracy, max_drop)
    identity = {"passed": None, "reason": "baseline has no dataset hash (legacy or none)"}
    if baseline_record and baseline_record.get("dataset_sha256") and dataset_sha:
        same = baseline_record["dataset_sha256"] == dataset_sha
        identity = {"passed": same, "baseline_sha256": baseline_record["dataset_sha256"],
                    "current_sha256": dataset_sha}
        if not same:
            failures.append("the dataset differs from the one the baseline was recorded on; "
                            "the comparison is not valid (re-record the baseline in a reviewed PR)")
    return {
        "min_quality": {"passed": accuracy >= min_accuracy - TOLERANCE, "threshold": min_accuracy,
                        "accuracy": accuracy},
        "regression": {
            "passed": None if baseline_acc is None else accuracy >= baseline_acc - max_drop - TOLERANCE,
            "baseline_accuracy": baseline_acc,
            "max_drop": max_drop,
            "floor": None if baseline_acc is None else baseline_acc - max_drop,
            "delta_pp": None if baseline_acc is None else (accuracy - baseline_acc) * 100,
        },
        "dataset_identity": identity,
        "failures": failures,
        "passed": not failures,
    }


# ---------------------------------------------------------------- baselines

LEGACY_LLAMA_NAMES = {"llama3.2", "llama3.2:3b", "llama3.2:latest"}


def baseline_key(mode, dataset, model=None):
    """Baselines are kept apart per mode, model and dataset (not per prompt: a prompt
    change is exactly what the gate must judge against the accepted baseline)."""
    return f"mock/{dataset}" if mode == "mock" else f"ollama/{model}/{dataset}"


def read_baseline_file(path):
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: baseline file must contain a JSON object")
    return data


def lookup_baseline(data, mode, dataset, model=None):
    record = data.get("records", {}).get(baseline_key(mode, dataset, model))
    if record:
        return dict(record)
    # Original format: {"mock": 0.967} (golden dataset only).
    legacy = data.get(mode)
    if isinstance(legacy, (int, float)) and dataset == "golden" and (
            mode == "mock" or model in LEGACY_LLAMA_NAMES):
        return {"accuracy": float(legacy), "legacy": True}
    return None


def strictest_baseline(paths, mode, dataset, model=None):
    """With several baseline files (e.g. the PR's and the base branch's), the gate uses
    the highest accepted accuracy, so a PR cannot pass by lowering its own baseline."""
    candidates = []
    for p in paths:
        record = lookup_baseline(read_baseline_file(p), mode, dataset, model)
        if record:
            candidates.append({**record, "source": str(p)})
    return max(candidates, key=lambda r: r["accuracy"]) if candidates else None


def update_baseline(path, report, allow_lower=False):
    """Record the report's accuracy as the accepted baseline. Returns (ok, message)."""
    if report["result"] == "ERROR":
        return False, "refused: the run had errors, so it cannot become a baseline"
    if report["kind"] == "experimental":
        return False, "refused: experimental runs (broken mock, degraded prompts) are never baselines"
    acc = report["metrics"]["accuracy"]
    if acc < MIN_ACCURACY - TOLERANCE:
        return False, f"refused: accuracy {acc:.3f} is below the minimum {MIN_ACCURACY:.2f}"
    data = read_baseline_file(path)
    key = report["baseline"]["key"]
    existing = lookup_baseline(data, report["mode"], report["dataset"]["id"], report["model"])
    if existing and acc < existing["accuracy"] - TOLERANCE and not allow_lower:
        return False, (f"refused: {acc:.3f} is lower than the accepted baseline "
                       f"{existing['accuracy']:.3f}. Fix the regression, or pass "
                       f"--allow-lower-baseline and justify it in review")
    record = {
        "accuracy": acc,
        "correct": report["metrics"]["correct"],
        "total": report["metrics"]["total"],
        "mode": report["mode"],
        "model": report["model"],
        "prompt_version": report["prompt_version"],
        "prompt_sha256": report["prompt_sha256"],
        "dataset": report["dataset"]["id"],
        "dataset_sha256": report["dataset"]["sha256"],
        "recorded_at": report["timestamp"],
        "git_commit": report["environment"].get("git_commit"),
        "run_id": report["run_id"],
    }
    new = {}
    if "mock" in data or key == "mock/golden":
        # Keep the original top-level field so old tooling still reads it.
        new["mock"] = round(acc, 3) if key == "mock/golden" else data["mock"]
    for k, v in data.items():
        if k not in ("mock", "records"):
            new[k] = v
    new["schema_version"] = 2
    new["records"] = {**data.get("records", {}), key: record}
    Path(path).write_text(json.dumps(new, indent=2) + "\n")
    return True, f"baseline '{key}' set to {acc:.4f} ({record['correct']}/{record['total']})"


# ---------------------------------------------------------------- running

@dataclass
class EvalConfig:
    mode: str = "mock"
    dataset: str = "golden"
    split: str = "all"
    model: Optional[str] = None
    host: Optional[str] = None
    prompt_version: str = PRODUCTION_PROMPT_VERSION
    mock_variant: str = "normal"
    timeout: float = DEFAULT_TIMEOUT
    retries: int = 1
    baseline_files: List[str] = field(default_factory=lambda: [str(BASELINE)])
    experiment: Optional[str] = None
    warmup: bool = True
    post: Optional[Callable] = None         # test hook: replaces the HTTP call
    progress: Optional[Callable] = None      # progress(i, n, row)


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def _kind(cfg):
    if cfg.mode == "mock":
        return "mock" if cfg.mock_variant == "normal" else "experimental"
    return "experimental" if PROMPTS[cfg.prompt_version]["status"] == "experimental" else "real"


def run_evaluation(cfg: EvalConfig) -> dict:
    """Runs one evaluation and returns the full report. Never raises for model or network
    problems: those produce result 'ERROR'. Raises ValueError for invalid configuration."""
    if cfg.mode not in ("mock", "ollama"):
        raise ValueError(f"unknown mode: {cfg.mode}")
    if cfg.mock_variant not in MOCK_VARIANTS:
        raise ValueError(f"unknown mock variant: {cfg.mock_variant}")
    if cfg.prompt_version not in PROMPTS:
        raise ValueError(f"unknown prompt version: {cfg.prompt_version}")

    name, path = resolve_dataset(cfg.dataset)
    items = select_split(read_jsonl(path), cfg.split)
    ds_id = dataset_id(name, cfg.split)
    model = resolve_model(cfg.model) if cfg.mode == "ollama" else None
    started = datetime.now(timezone.utc)
    report = {
        "run_id": f"{started.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}",
        "timestamp": started.isoformat(timespec="seconds"),
        "kind": _kind(cfg),
        "experiment": cfg.experiment,
        "mode": cfg.mode,
        "model": model,
        "prompt_version": cfg.prompt_version if cfg.mode == "ollama" else None,
        "prompt_status": PROMPTS[cfg.prompt_version]["status"] if cfg.mode == "ollama" else None,
        "prompt_sha256": prompt_sha256(cfg.prompt_version) if cfg.mode == "ollama" else None,
        "mock_variant": cfg.mock_variant if cfg.mode == "mock" else None,
        "settings": ({"temperature": TEMPERATURE, "seed": SEED, "timeout_s": cfg.timeout,
                      "retries": cfg.retries, "structured_output": True}
                     if cfg.mode == "ollama" else {}),
        "dataset": {"id": ds_id, "name": name, "split": cfg.split,
                    "path": str(Path(path).resolve().relative_to(ROOT)) if Path(path).resolve().is_relative_to(ROOT) else str(path),
                    "size": len(items), "sha256": rows_sha256(items) if items else None},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "git_commit": _git_commit()},
        "baseline": {"key": baseline_key(cfg.mode, ds_id, model)},
        "metrics": None, "latency": None, "gates": None,
        "result": None, "errors": [], "rows": [],
    }

    problems = validate_rows(items, LABELS)
    if problems:
        report.update(result="ERROR", errors=[f"invalid dataset: {p}" for p in problems])
        return report

    if cfg.mode == "ollama" and cfg.post is None:
        ok, message, version = check_ollama(cfg.host, model)
        report["environment"]["ollama_version"] = version
        report["environment"]["ollama_host"] = resolve_host(cfg.host)
        if not ok:
            report.update(result="ERROR", errors=[message])
            return report
        if cfg.warmup:
            # One untimed request loads the model into memory, so the first ticket's
            # latency is not inflated by model loading. Its answer is discarded.
            w = classify_ollama_detailed("warm-up", model=model, host=cfg.host,
                                         prompt_version=cfg.prompt_version, timeout=cfg.timeout)
            report["settings"]["warmup"] = {"status": w.status, "latency_ms": w.latency_ms}

    rules = MOCK_VARIANTS[cfg.mock_variant]
    rows, consecutive_infra = [], 0
    t0 = time.perf_counter()
    for i, item in enumerate(items, 1):
        if cfg.mode == "mock":
            s = time.perf_counter()
            label = classify_mock(item["text"], rules=rules)
            pred = {"predicted": label, "status": "ok", "latency_ms": (time.perf_counter() - s) * 1000,
                    "error": None, "raw": None}
        else:
            for _attempt in range(cfg.retries + 1):
                p = classify_ollama_detailed(item["text"], model=model, host=cfg.host,
                                             prompt_version=cfg.prompt_version,
                                             timeout=cfg.timeout, post=cfg.post)
                if p.status != "infra_error":
                    break
            pred = {"predicted": p.label, "status": p.status, "latency_ms": p.latency_ms,
                    "error": p.error, "raw": p.raw}
        row = {**item, **pred, "correct": pred["predicted"] == item["expected"]}
        rows.append(row)
        if cfg.progress:
            cfg.progress(i, len(items), row)
        consecutive_infra = consecutive_infra + 1 if pred["status"] == "infra_error" else 0
        if consecutive_infra >= MAX_CONSECUTIVE_INFRA_ERRORS:
            report["errors"].append(f"stopped after {consecutive_infra} consecutive infrastructure "
                                    f"errors; last: {pred['error']}")
            break
    runtime = time.perf_counter() - t0

    report["rows"] = rows
    report["metrics"] = score(rows)
    report["latency"] = latency_stats(rows, runtime)
    baseline = strictest_baseline(cfg.baseline_files, cfg.mode, ds_id, model)
    report["baseline"]["record"] = baseline
    report["baseline"]["files"] = [str(p) for p in cfg.baseline_files]
    report["gates"] = evaluate_gates(report["metrics"]["accuracy"], baseline, report["dataset"]["sha256"])

    infra = report["metrics"]["infra_errors"]
    if infra or len(rows) < len(items):
        report["errors"].insert(0, f"{infra} infrastructure error(s); {len(items) - len(rows)} ticket(s) "
                                   f"not run. The run is incomplete and is not scored as PASS.")
        report["result"] = "ERROR"
    else:
        report["result"] = "PASS" if report["gates"]["passed"] else "FAIL"
    return report


def exit_code_for(report):
    return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL}.get(report["result"], EXIT_ERROR)


def summary_of(report):
    """One-line-per-run record for the history file and the dashboard."""
    m, lat, g = report.get("metrics") or {}, report.get("latency") or {}, report.get("gates") or {}
    return {
        "run_id": report["run_id"], "timestamp": report["timestamp"], "kind": report["kind"],
        "experiment": report.get("experiment"), "mode": report["mode"], "model": report["model"],
        "prompt_version": report["prompt_version"], "mock_variant": report["mock_variant"],
        "dataset": report["dataset"]["id"], "accuracy": m.get("accuracy"), "correct": m.get("correct"),
        "total": m.get("total"), "invalid_responses": m.get("invalid_responses"),
        "infra_errors": m.get("infra_errors"),
        "baseline_accuracy": (g.get("regression") or {}).get("baseline_accuracy"),
        "avg_latency_ms": lat.get("avg_ms"), "total_runtime_s": lat.get("total_runtime_s"),
        "result": report["result"],
    }


def save_report(report, results_dir=RESULTS_DIR, output=None):
    """Writes results/<run_id>.json, results/<mode>.json (latest, as before), appends to
    results/history.jsonl, and optionally copies to --output. Returns the written paths."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    paths = [results_dir / f"{report['run_id']}.json", results_dir / f"{report['mode']}.json"]
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        paths.append(Path(output))
    for p in paths:
        p.write_text(text + "\n")
    with open(results_dir / HISTORY_FILE, "a") as f:
        f.write(json.dumps(summary_of(report)) + "\n")
    return paths


def print_report(report, out=None):
    w = lambda s="": print(s, file=out or sys.stdout)  # noqa: E731
    who = report["mode"] if report["mode"] == "mock" else f"ollama  model={report['model']}  prompt={report['prompt_version']}"
    if report["mode"] == "mock" and report["mock_variant"] != "normal":
        who += f"  variant={report['mock_variant']}  [EXPERIMENTAL]"
    if report["kind"] == "experimental" and report["mode"] == "ollama":
        who += "  [EXPERIMENTAL]"
    w(f"Mode: {who}")
    w(f"Dataset: {report['dataset']['id']} ({report['dataset']['size']} tickets)")
    m = report.get("metrics")
    if m:
        base = (report["gates"]["regression"]["baseline_accuracy"])
        w(f"Accuracy: {m['correct']}/{m['total']} = {m['accuracy']:.3f}"
          f"  (baseline: {f'{base:.3f}' if base is not None else 'none'})")
        w("Recall per label:")
        for label, recall in m["recall_per_label"].items():
            w(f"  {label:<10} {'n/a' if recall is None else round(recall, 3)}")
        if m["invalid_responses"] or m["infra_errors"]:
            w(f"Invalid model responses: {m['invalid_responses']}   Infrastructure errors: {m['infra_errors']}")
        lat = report["latency"]
        if lat and lat["avg_ms"] is not None:
            w(f"Latency: avg {lat['avg_ms']:.1f} ms, p95 {lat['p95_ms']:.1f} ms, "
              f"total runtime {lat['total_runtime_s']:.2f} s")
        misses = [r for r in report["rows"] if not r["correct"]]
        if misses:
            w("Misclassified tickets:")
            for r in misses:
                w(f"  {r['id']}: expected={r['expected']} got={r['predicted']}  \"{r['text']}\"")
    if report["result"] == "ERROR":
        w("RESULT: ERROR (evaluation could not complete)")
        for e in report["errors"]:
            w(f"  - {e}")
    elif report["result"] == "FAIL":
        w("RESULT: FAIL")
        for f in report["gates"]["failures"]:
            w(f"  - {f}")
    else:
        w("RESULT: PASS")


def build_parser():
    p = argparse.ArgumentParser(description="Evaluate the ticket classifier and apply the regression gates.")
    p.add_argument("--mode", choices=["mock", "ollama"], default="mock")
    p.add_argument("--model", help="Ollama model (default: $OLLAMA_MODEL or llama3.2:3b)")
    p.add_argument("--host", help="Ollama host (default: $OLLAMA_HOST or http://localhost:11434)")
    p.add_argument("--dataset", default="golden", help="golden | expanded | path to a .jsonl file")
    p.add_argument("--split", choices=["all", "dev", "test"], default="all")
    p.add_argument("--prompt", dest="prompt_version", choices=list(PROMPTS), default=PRODUCTION_PROMPT_VERSION)
    p.add_argument("--mock-variant", choices=list(MOCK_VARIANTS), default="normal")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds per request")
    p.add_argument("--retries", type=int, default=1, help="retries per ticket on infrastructure errors")
    p.add_argument("--baseline-file", action="append", dest="baseline_files",
                   help="baseline file(s); repeatable. The strictest matching record is used. "
                        "Default: baseline.json")
    p.add_argument("--update-baseline", action="store_true",
                   help="accept this run as the baseline (refused if it fails the minimum or lowers it)")
    p.add_argument("--allow-lower-baseline", action="store_true",
                   help="with --update-baseline: allow recording a lower baseline (needs review)")
    p.add_argument("--experiment", help="label stored in the result file, e.g. 'C-original-prompt'")
    p.add_argument("--output", help="also write the full JSON report to this path")
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    p.add_argument("--no-warmup", action="store_true", help="skip the untimed warm-up request")
    p.add_argument("--quiet", action="store_true", help="no per-ticket progress output")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    baseline_files = args.baseline_files or [str(BASELINE)]

    def progress(i, n, row):
        if not args.quiet and args.mode == "ollama":
            mark = "ok " if row["correct"] else ("ERR" if row["status"] != "ok" else "x  ")
            print(f"  [{i:>3}/{n}] {mark} {row['id']:<5} -> {row['predicted']:<12} "
                  f"({row['latency_ms']:.0f} ms)", file=sys.stderr, flush=True)

    try:
        report = run_evaluation(EvalConfig(
            mode=args.mode, dataset=args.dataset, split=args.split, model=args.model, host=args.host,
            prompt_version=args.prompt_version, mock_variant=args.mock_variant, timeout=args.timeout,
            retries=args.retries, baseline_files=baseline_files, experiment=args.experiment,
            warmup=not args.no_warmup, progress=progress,
        ))
    except (ValueError, FileNotFoundError) as e:
        print(f"RESULT: ERROR\n  - {e}")
        return EXIT_ERROR

    print_report(report)
    paths = save_report(report, args.results_dir, args.output)
    print(f"Saved: {paths[0]}" + (f" and {paths[-1]}" if args.output else ""))

    if args.update_baseline:
        if args.baseline_files and len(args.baseline_files) > 1:
            print("--update-baseline needs exactly one --baseline-file")
            return EXIT_FAIL
        ok, message = update_baseline(baseline_files[0], report, allow_lower=args.allow_lower_baseline)
        print(message[0].upper() + message[1:] if ok else message)
        if not ok:
            return EXIT_ERROR if report["result"] == "ERROR" else EXIT_FAIL
        return EXIT_PASS
    return exit_code_for(report)


if __name__ == "__main__":
    sys.exit(main())
