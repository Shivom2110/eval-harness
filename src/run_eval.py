"""Run the classifier over the golden dataset, score it, and decide pass or fail.

Usage:
  python src/run_eval.py --mode mock                     # offline, free
  python src/run_eval.py --mode ollama                   # real LLM, free, needs Ollama running
  python src/run_eval.py --mode mock --update-baseline   # accept current score as the new baseline

Exit code 0 means PASS, 1 means FAIL. CI uses the exit code to block a merge.
"""

import argparse
import json
import sys
import urllib.error
from pathlib import Path

from classifier import LABELS, classify

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "golden.jsonl"
BASELINE = ROOT / "baseline.json"
RESULTS_DIR = ROOT / "results"

# Gate 1: the feature must be at least this accurate, full stop.
MIN_ACCURACY = 0.80
# Gate 2: accuracy may not fall more than this below the saved baseline.
# 0.05 lets one ticket of 30 flip (LLM answers can vary run to run), blocks two.
MAX_DROP = 0.05


def load_dataset(path=DATASET):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def score(rows):
    """rows: list of dicts with 'expected' and 'predicted'. Returns metrics."""
    correct = sum(r["predicted"] == r["expected"] for r in rows)
    per_label = {}
    for label in LABELS:
        of_label = [r for r in rows if r["expected"] == label]
        hits = sum(r["predicted"] == label for r in of_label)
        per_label[label] = round(hits / len(of_label), 3) if of_label else None
    return {
        "total": len(rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 3),
        "recall_per_label": per_label,
    }


def check_gates(accuracy, baseline_accuracy):
    """Returns a list of failure messages. Empty list means PASS."""
    failures = []
    if accuracy < MIN_ACCURACY:
        failures.append(f"accuracy {accuracy:.3f} is below the minimum {MIN_ACCURACY:.2f}")
    if baseline_accuracy is not None and accuracy < baseline_accuracy - MAX_DROP:
        failures.append(
            f"accuracy {accuracy:.3f} dropped more than {MAX_DROP:.2f} "
            f"below the baseline {baseline_accuracy:.3f}"
        )
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mock", "ollama"], default="mock")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()

    rows = []
    try:
        for item in load_dataset():
            predicted = classify(item["text"], mode=args.mode)
            rows.append({**item, "predicted": predicted})
    except urllib.error.URLError as e:
        print(f"Could not reach Ollama ({e.reason}). Is it running? Try: ollama pull llama3.2")
        return 2

    metrics = score(rows)
    baselines = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    baseline_accuracy = baselines.get(args.mode)

    print(f"Mode: {args.mode}")
    print(f"Accuracy: {metrics['correct']}/{metrics['total']} = {metrics['accuracy']:.3f}"
          f"  (baseline: {baseline_accuracy if baseline_accuracy is not None else 'none'})")
    print("Recall per label:")
    for label, recall in metrics["recall_per_label"].items():
        print(f"  {label:<10} {recall}")
    misses = [r for r in rows if r["predicted"] != r["expected"]]
    if misses:
        print("Misclassified tickets:")
        for r in misses:
            print(f"  {r['id']}: expected={r['expected']} got={r['predicted']}  \"{r['text']}\"")

    RESULTS_DIR.mkdir(exist_ok=True)
    report = {"mode": args.mode, "metrics": metrics, "baseline": baseline_accuracy, "rows": rows}
    (RESULTS_DIR / f"{args.mode}.json").write_text(json.dumps(report, indent=2))

    if args.update_baseline:
        baselines[args.mode] = metrics["accuracy"]
        BASELINE.write_text(json.dumps(baselines, indent=2) + "\n")
        print(f"Baseline for '{args.mode}' set to {metrics['accuracy']:.3f}")
        return 0

    failures = check_gates(metrics["accuracy"], baseline_accuracy)
    if failures:
        print("RESULT: FAIL")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
