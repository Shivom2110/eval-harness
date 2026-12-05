"""Compare models (or prompts) on the same dataset with the same settings and scoring.

Run new evaluations (each model is gated only against ITS OWN baseline):
  python src/compare_models.py --models llama3.2:3b qwen2.5:3b --dataset golden --prompt v3

Summarise result files that already exist (no model needed):
  python src/compare_models.py --from-results experiments/results

Baselines are never updated by this script.
"""

import argparse
import json
import sys
from pathlib import Path

from classifier import LABELS
from prompts import PRODUCTION_PROMPT_VERSION, PROMPTS
from run_eval import EvalConfig, print_report, run_evaluation, save_report, RESULTS_DIR

COLUMNS = ["experiment", "model", "prompt", "dataset", "accuracy", "correct", "invalid",
           "avg_latency_ms", "runtime_s", "result"] + [f"recall_{l}" for l in LABELS]


def row_of(report):
    m, lat = report.get("metrics") or {}, report.get("latency") or {}
    row = {
        "experiment": report.get("experiment") or report["run_id"],
        "model": report["model"] or f"mock ({report.get('mock_variant')})",
        "prompt": report.get("prompt_version") or "-",
        "dataset": report["dataset"]["id"],
        "accuracy": m.get("accuracy"),
        "correct": f"{m.get('correct')}/{m.get('total')}" if m else "-",
        "invalid": m.get("invalid_responses"),
        "avg_latency_ms": lat.get("avg_ms"),
        "runtime_s": lat.get("total_runtime_s"),
        "result": report["result"],
    }
    for label in LABELS:
        row[f"recall_{label}"] = (m.get("recall_per_label") or {}).get(label)
    return row


def to_markdown(rows):
    def fmt(v, key):
        if v is None:
            return "-"
        if isinstance(v, float):
            if key == "accuracy" or key.startswith("recall"):
                return f"{v:.3f}"
            return f"{v:.0f}" if key == "avg_latency_ms" else f"{v:.1f}"
        return str(v)
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(fmt(r[c], c) for c in COLUMNS) + " |" for r in rows]
    return "\n".join(lines)


def load_results(folder):
    reports = []
    for p in sorted(Path(folder).glob("*.json")):
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "run_id" in data and "dataset" in data:
            reports.append(data)
    return reports


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["llama3.2:3b", "qwen2.5:3b"])
    ap.add_argument("--dataset", default="golden")
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--prompt", default=PRODUCTION_PROMPT_VERSION, choices=list(PROMPTS))
    ap.add_argument("--from-results", metavar="DIR", help="summarise existing result files instead of running")
    ap.add_argument("--output", help="write the table (markdown) and data (json) next to this path")
    args = ap.parse_args(argv)

    if args.from_results:
        reports = load_results(args.from_results)
        if not reports:
            print(f"No result files in {args.from_results}")
            return 1
    else:
        reports = []
        for model in args.models:
            print(f"--- {model}", flush=True)
            report = run_evaluation(EvalConfig(mode="ollama", model=model, dataset=args.dataset,
                                               split=args.split, prompt_version=args.prompt,
                                               experiment=f"compare-{args.dataset}-{args.prompt}"))
            print_report(report)
            save_report(report, RESULTS_DIR)
            reports.append(report)

    rows = [row_of(r) for r in reports]
    table = to_markdown(rows)
    print()
    print(table)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".md").write_text(table + "\n")
        out.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    return 0 if all(r["result"] != "ERROR" for r in reports) else 2


if __name__ == "__main__":
    sys.exit(main())
