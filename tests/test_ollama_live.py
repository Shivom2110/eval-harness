"""Integration tests against a REAL local Ollama. Skipped unless RUN_OLLAMA_LIVE=1.

  RUN_OLLAMA_LIVE=1 python -m pytest -m live -v
"""

import os

import pytest

from classifier import LABELS, check_ollama, classify_ollama_detailed, resolve_model
from run_eval import EvalConfig, run_evaluation

pytestmark = pytest.mark.live

if os.environ.get("RUN_OLLAMA_LIVE") != "1":
    pytest.skip("set RUN_OLLAMA_LIVE=1 to run real Ollama tests", allow_module_level=True)

OK, WHY, _ = check_ollama()
if not OK:
    pytest.skip(WHY, allow_module_level=True)


def test_real_model_returns_a_valid_label():
    p = classify_ollama_detailed("I was charged twice for my subscription, please refund me.")
    assert p.status == "ok" and p.label in LABELS and p.latency_ms > 0


def test_real_model_is_repeatable_at_temperature_zero():
    text = "My parcel says delivered but it never arrived."
    first = classify_ollama_detailed(text).label
    assert all(classify_ollama_detailed(text).label == first for _ in range(2))


def test_real_model_obvious_tickets():
    assert classify_ollama_detailed("Where is my package? Tracking hasn't moved in a week.").label == "shipping"
    assert classify_ollama_detailed("I forgot my password and can't log in.").label == "account"


def test_real_end_to_end_golden_run(tmp_path):
    r = run_evaluation(EvalConfig(mode="ollama", baseline_files=[str(tmp_path / "none.json")]))
    assert r["result"] in ("PASS", "FAIL")          # never ERROR when Ollama is up
    assert r["metrics"]["infra_errors"] == 0
    assert r["model"] == resolve_model()
