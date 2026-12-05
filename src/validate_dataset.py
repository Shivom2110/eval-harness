"""Validate the evaluation datasets. Exit 0 if all are valid, 1 otherwise.

Usage:
  python src/validate_dataset.py                 # all registered datasets
  python src/validate_dataset.py golden          # one dataset
  python src/validate_dataset.py path/to.jsonl   # any file (basic checks only)

Checks: required fields, valid labels, unique ids, no duplicate ticket text,
expected size and per-label balance, valid split values and sizes, and no ticket
text shared between the original golden set and the expanded set.
"""

import sys
from collections import Counter

from classifier import LABELS
from dataset import DATASETS, EXPECTED_SHAPE, _normalize, read_jsonl, resolve_dataset, validate_rows


def validate(name_or_path):
    name, path = resolve_dataset(name_or_path)
    rows = read_jsonl(path)
    shape = EXPECTED_SHAPE.get(name, {}) if name_or_path in DATASETS else {}
    problems = validate_rows(rows, LABELS, shape.get("total"), shape.get("per_label"), shape.get("splits"))
    return name, rows, problems


def main(argv=None):
    targets = (argv if argv is not None else sys.argv[1:]) or list(DATASETS)
    ok, texts = True, {}
    for target in targets:
        try:
            name, rows, problems = validate(target)
        except (ValueError, FileNotFoundError) as e:
            print(f"[FAIL] {target}: {e}")
            ok = False
            continue
        texts[name] = {_normalize(r.get("text", "")) for r in rows}
        counts = Counter(r.get("expected") for r in rows)
        splits = Counter(r.get("split") for r in rows if "split" in r)
        status = "OK  " if not problems else "FAIL"
        print(f"[{status}] {name}: {len(rows)} tickets, per label {dict(counts)}"
              + (f", splits {dict(splits)}" if splits else ""))
        for p in problems:
            print(f"       - {p}")
        ok &= not problems
    if "golden" in texts and "expanded" in texts:
        shared = texts["golden"] & texts["expanded"]
        if shared:
            ok = False
            print(f"[FAIL] {len(shared)} ticket(s) appear in both golden and expanded: {sorted(shared)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
