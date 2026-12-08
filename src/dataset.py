"""Loading, selecting and validating evaluation datasets."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Named datasets. "golden" is the original 30-ticket set and is never modified.
DATASETS = {
    "golden": DATA_DIR / "golden.jsonl",
    "expanded": DATA_DIR / "expanded.jsonl",
}
SPLITS = ("all", "dev", "test")

# Expected shape of each named dataset, enforced by validation.
EXPECTED_SHAPE = {
    "golden": {"total": 30, "per_label": 6, "splits": None},
    "expanded": {"total": 100, "per_label": 20, "splits": {"dev": 40, "test": 60}},
}


def resolve_dataset(name_or_path: str):
    """Returns (name, path). Accepts a registered name or a path to a .jsonl file."""
    if name_or_path in DATASETS:
        return name_or_path, DATASETS[name_or_path]
    path = Path(name_or_path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {name_or_path} (known: {', '.join(DATASETS)})")
    return path.stem, path


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON ({e})") from e
    return rows


def select_split(rows, split="all"):
    if split in (None, "all"):
        return list(rows)
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if not any("split" in r for r in rows):
        raise ValueError(f"split {split!r} requested but this dataset has no 'split' field")
    return [r for r in rows if r.get("split") == split]


def load_dataset(path=DATASETS["golden"], split="all"):
    return select_split(read_jsonl(path), split)


def dataset_id(name: str, split: str = "all") -> str:
    return name if split in (None, "all") else f"{name}-{split}"


def rows_sha256(rows) -> str:
    """Content hash of the evaluated tickets (id, text, expected), independent of key order."""
    canonical = json.dumps(
        [{"id": r.get("id"), "text": r.get("text"), "expected": r.get("expected")} for r in rows],
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _normalize(text: str) -> str:
    return " ".join(str(text).lower().split())


def validate_rows(rows, labels, expected_total=None, expected_per_label=None,
                  expected_splits=None):
    """Returns a list of problems. An empty list means the dataset is valid."""
    problems = []
    if not rows:
        return ["dataset is empty"]
    ids, texts = Counter(), Counter()
    for i, r in enumerate(rows, 1):
        where = f"row {i} (id={r.get('id')!r})"
        for field in ("id", "text", "expected"):
            if not isinstance(r.get(field), str) or not r.get(field).strip():
                problems.append(f"{where}: missing or empty '{field}'")
        if r.get("expected") is not None and r.get("expected") not in labels:
            problems.append(f"{where}: invalid expected label {r.get('expected')!r}")
        if expected_splits and r.get("split") not in expected_splits:
            problems.append(f"{where}: invalid split {r.get('split')!r}")
        ids[r.get("id")] += 1
        texts[_normalize(r.get("text", ""))] += 1
    problems += [f"duplicate id {i!r} ({n} times)" for i, n in ids.items() if n > 1]
    problems += [f"duplicate ticket text {t!r} ({n} times)" for t, n in texts.items() if n > 1]
    if expected_total is not None and len(rows) != expected_total:
        problems.append(f"expected {expected_total} tickets, found {len(rows)}")
    if expected_per_label is not None:
        counts = Counter(r.get("expected") for r in rows)
        for label in labels:
            if counts.get(label, 0) != expected_per_label:
                problems.append(f"label {label!r}: expected {expected_per_label} tickets, found {counts.get(label, 0)}")
    if expected_splits:
        counts = Counter(r.get("split") for r in rows)
        for split, n in expected_splits.items():
            if counts.get(split, 0) != n:
                problems.append(f"split {split!r}: expected {n} tickets, found {counts.get(split, 0)}")
    return problems


def validate_named_dataset(name, labels):
    shape = EXPECTED_SHAPE.get(name, {})
    rows = read_jsonl(DATASETS[name])
    return rows, validate_rows(rows, labels, shape.get("total"), shape.get("per_label"), shape.get("splits"))
