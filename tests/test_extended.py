"""Extended unit tests: datasets, metrics, gates, baselines, the Ollama client
(against a fake local server), the evaluation runner and the CLI.
No real model is needed; see test_ollama_live.py for the real integration tests."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from classifier import (
    DEFAULT_MODEL, LABELS, MOCK_VARIANTS, OllamaInfraError, build_payload, check_ollama,
    classify, classify_mock, classify_ollama, classify_ollama_detailed, parse_reply, resolve_host,
    resolve_model,
)
from dataset import (
    DATASETS, load_dataset, read_jsonl, rows_sha256, select_split, validate_named_dataset,
    validate_rows,
)
from prompts import PRODUCTION_PROMPT_VERSION, PROMPTS, render_prompt
import run_eval
from run_eval import (
    EvalConfig, MAX_DROP, MIN_ACCURACY, baseline_key, check_gates, evaluate_gates, exit_code_for,
    lookup_baseline, main, run_evaluation, save_report, score, strictest_baseline, update_baseline,
)
import validate_dataset

ROOT = Path(__file__).resolve().parent.parent


def rows_with(correct, total, label="billing"):
    """total rows of one label, the first `correct` of them right."""
    return [{"expected": label, "predicted": label if i < correct else "other"} for i in range(total)]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


# ------------------------------------------------------------------ datasets

def test_original_golden_dataset_is_unchanged_and_balanced():
    rows, problems = validate_named_dataset("golden", LABELS)
    assert problems == []
    assert len(rows) == 30
    assert all(sum(r["expected"] == l for r in rows) == 6 for l in LABELS)
    assert [r["id"] for r in rows] == [f"t{i:02d}" for i in range(1, 31)]


def test_expanded_dataset_is_valid_balanced_and_split():
    rows, problems = validate_named_dataset("expanded", LABELS)
    assert problems == []
    assert len(rows) == 100
    for label in LABELS:
        of_label = [r for r in rows if r["expected"] == label]
        assert len(of_label) == 20
        assert sum(r["split"] == "dev" for r in of_label) == 8
    assert len(select_split(rows, "dev")) == 40 and len(select_split(rows, "test")) == 60


def test_expanded_does_not_reuse_golden_tickets():
    golden = {r["text"].lower() for r in read_jsonl(DATASETS["golden"])}
    assert not golden & {r["text"].lower() for r in read_jsonl(DATASETS["expanded"])}


def test_validation_detects_duplicate_ids():
    rows = [{"id": "a", "text": "x", "expected": "billing"}, {"id": "a", "text": "y", "expected": "other"}]
    assert any("duplicate id" in p for p in validate_rows(rows, LABELS))


def test_validation_detects_duplicate_text_ignoring_case_and_spaces():
    rows = [{"id": "a", "text": "Hello  there", "expected": "other"},
            {"id": "b", "text": "hello there", "expected": "other"}]
    assert any("duplicate ticket text" in p for p in validate_rows(rows, LABELS))


def test_validation_detects_invalid_label_and_missing_fields():
    rows = [{"id": "a", "text": "x", "expected": "refunds"}, {"id": "b", "expected": "billing"}]
    problems = validate_rows(rows, LABELS)
    assert any("invalid expected label 'refunds'" in p for p in problems)
    assert any("missing or empty 'text'" in p for p in problems)


def test_validation_checks_balance_and_size():
    rows = [{"id": "a", "text": "x", "expected": "billing"}]
    problems = validate_rows(rows, LABELS, expected_total=2, expected_per_label=1)
    assert any("expected 2 tickets" in p for p in problems)
    assert any("label 'other'" in p for p in problems)


def test_empty_dataset_is_invalid():
    assert validate_rows([], LABELS) == ["dataset is empty"]


def test_split_requires_split_field():
    with pytest.raises(ValueError):
        select_split([{"id": "a", "text": "x", "expected": "other"}], "dev")


def test_dataset_hash_depends_on_content_only():
    a = [{"id": "1", "text": "x", "expected": "other", "tags": ["a"]}]
    b = [{"expected": "other", "text": "x", "id": "1", "split": "dev"}]
    assert rows_sha256(a) == rows_sha256(b)
    assert rows_sha256(a) != rows_sha256([{**a[0], "expected": "billing"}])


def test_validate_dataset_cli(tmp_path, capsys):
    assert validate_dataset.main([]) == 0
    bad = write_jsonl(tmp_path / "bad.jsonl", [{"id": "a", "text": "x", "expected": "nope"},
                                               {"id": "a", "text": "y", "expected": "other"}])
    assert validate_dataset.main([str(bad)]) == 1
    assert "invalid expected label" in capsys.readouterr().out


# ------------------------------------------------------------------ metrics

def test_accuracy_is_unrounded():
    m = score(rows_with(29, 30))
    assert m["accuracy"] == 29 / 30
    assert m["correct"] == 29 and m["incorrect"] == 1 and m["total"] == 30


def test_recall_per_label_and_precision():
    rows = [
        {"expected": "billing", "predicted": "billing"},
        {"expected": "billing", "predicted": "account"},
        {"expected": "account", "predicted": "account"},
        {"expected": "shipping", "predicted": "shipping"},
    ]
    m = score(rows)
    assert m["recall_per_label"] == {"billing": 0.5, "technical": None, "account": 1.0,
                                     "shipping": 1.0, "other": None}
    assert m["precision_per_label"]["account"] == 0.5
    assert m["precision_per_label"]["technical"] is None


def test_confusion_matrix_counts_and_invalid_column():
    rows = [
        {"expected": "billing", "predicted": "billing"},
        {"expected": "billing", "predicted": "shipping"},
        {"expected": "other", "predicted": "error:bad_output", "status": "invalid_response"},
        {"expected": "other", "predicted": "error:unknown_label:refund", "status": "invalid_response"},
    ]
    m = score(rows)
    cm = m["confusion_matrix"]
    assert cm["columns"] == LABELS + ["invalid"]
    assert cm["matrix"]["billing"]["billing"] == 1
    assert cm["matrix"]["billing"]["shipping"] == 1
    assert cm["matrix"]["other"]["invalid"] == 2
    assert sum(sum(r.values()) for r in cm["matrix"].values()) == 4
    assert m["invalid_responses"] == 2 and m["infra_errors"] == 0


def test_infra_errors_are_counted_separately_from_invalid_responses():
    rows = [{"expected": "billing", "predicted": "error:infra", "status": "infra_error"},
            {"expected": "billing", "predicted": "error:bad_output", "status": "invalid_response"}]
    m = score(rows)
    assert m["infra_errors"] == 1 and m["invalid_responses"] == 1


def test_score_rejects_empty_dataset():
    with pytest.raises(ValueError):
        score([])


def test_latency_stats():
    stats = run_eval.latency_stats([{"latency_ms": v} for v in (10, 20, 30, 40)], 1.5)
    assert stats["avg_ms"] == 25 and stats["median_ms"] == 25 and stats["max_ms"] == 40
    assert stats["total_runtime_s"] == 1.5


# ------------------------------------------------------------------ gates

def test_minimum_gate_exact_boundary():
    assert check_gates(0.80, None) == []                 # exactly the minimum passes
    assert len(check_gates(0.7999, None)) == 1
    assert check_gates(24 / 30, None) == []              # 24/30 == 0.8 exactly


def test_minimum_gate_uses_unrounded_accuracy():
    # 0.7996 would round to 0.800 and wrongly pass if the gate used rounded values.
    assert round(0.7996, 3) == 0.8
    assert len(check_gates(0.7996, None)) == 1


def test_regression_gate_exact_boundary():
    # 0.90 - 0.05 is 0.8500000000000001 in floating point; exactly 0.85 must still pass.
    assert check_gates(0.85, 0.90) == []
    assert len(check_gates(0.8499, 0.90)) == 1


def test_one_ticket_regression_is_tolerated_two_are_not():
    base = 29 / 30
    assert check_gates(28 / 30, base) == []              # one ticket flipped: allowed
    failures = check_gates(27 / 30, base)                # two flipped: regression
    assert len(failures) == 1 and "dropped more than 0.05" in failures[0]


def test_both_gates_can_fail_together():
    assert len(check_gates(23 / 30, 29 / 30)) == 2


def test_missing_baseline_applies_only_minimum_gate():
    g = evaluate_gates(0.81, None)
    assert g["passed"] and g["regression"]["passed"] is None
    assert not evaluate_gates(0.79, None)["passed"]


def test_gate_report_delta_and_floor():
    g = evaluate_gates(0.8, {"accuracy": 0.9})
    assert g["regression"]["delta_pp"] == pytest.approx(-10)
    assert g["regression"]["floor"] == pytest.approx(0.85)
    assert g["min_quality"]["passed"] and not g["regression"]["passed"]


def test_dataset_identity_mismatch_fails():
    g = evaluate_gates(0.95, {"accuracy": 0.9, "dataset_sha256": "aaa"}, dataset_sha="bbb")
    assert not g["passed"] and g["dataset_identity"]["passed"] is False
    assert evaluate_gates(0.95, {"accuracy": 0.9, "dataset_sha256": "aaa"}, dataset_sha="aaa")["passed"]


# ------------------------------------------------------------------ baselines

def test_missing_baseline_file_returns_none(tmp_path):
    assert strictest_baseline([tmp_path / "nope.json"], "mock", "golden") is None


def test_legacy_baseline_format_is_read(tmp_path):
    p = tmp_path / "b.json"
    p.write_text('{"mock": 0.967}')
    assert strictest_baseline([p], "mock", "golden")["accuracy"] == 0.967
    assert strictest_baseline([p], "mock", "expanded") is None   # legacy applies to golden only
    assert strictest_baseline([p], "ollama", "golden", "llama3.2:3b") is None


def test_baselines_are_separate_per_model_and_dataset():
    data = {"records": {
        baseline_key("ollama", "golden", "llama3.2:3b"): {"accuracy": 0.9},
        baseline_key("ollama", "golden", "qwen2.5:3b"): {"accuracy": 0.8},
        baseline_key("ollama", "expanded-test", "llama3.2:3b"): {"accuracy": 0.7},
    }}
    assert lookup_baseline(data, "ollama", "golden", "llama3.2:3b")["accuracy"] == 0.9
    assert lookup_baseline(data, "ollama", "golden", "qwen2.5:3b")["accuracy"] == 0.8
    assert lookup_baseline(data, "ollama", "expanded-test", "llama3.2:3b")["accuracy"] == 0.7
    assert lookup_baseline(data, "ollama", "golden", "mistral:7b") is None
    assert lookup_baseline(data, "mock", "golden") is None


def test_strictest_baseline_wins_so_a_pr_cannot_lower_its_own_bar(tmp_path):
    base = tmp_path / "base.json"
    pr = tmp_path / "pr.json"
    base.write_text(json.dumps({"records": {"mock/golden": {"accuracy": 0.95}}}))
    pr.write_text(json.dumps({"records": {"mock/golden": {"accuracy": 0.70}}}))
    chosen = strictest_baseline([pr, base], "mock", "golden")
    assert chosen["accuracy"] == 0.95 and chosen["source"] == str(base)


def _report(tmp_path, accuracy_rows=(29, 30), kind="mock", result=None):
    rows = rows_with(*accuracy_rows)
    for r in rows:
        r.update(id="x", text="t")
    m = score(rows)
    return {
        "run_id": "r1", "timestamp": "2026-01-01T00:00:00+00:00", "kind": kind, "mode": "mock",
        "model": None, "prompt_version": None, "prompt_sha256": None,
        "dataset": {"id": "golden", "sha256": "abc"}, "metrics": m,
        "environment": {"git_commit": "deadbee"},
        "baseline": {"key": "mock/golden"},
        "result": result or ("PASS" if m["accuracy"] >= 0.8 else "FAIL"),
    }


def test_update_baseline_writes_metadata_and_keeps_legacy_field(tmp_path):
    p = tmp_path / "b.json"
    p.write_text('{"mock": 0.967}')
    ok, msg = update_baseline(p, _report(tmp_path, (30, 30)))
    assert ok, msg
    data = json.loads(p.read_text())
    assert data["mock"] == 1.0
    rec = data["records"]["mock/golden"]
    assert rec["accuracy"] == 1.0 and rec["correct"] == 30 and rec["dataset_sha256"] == "abc"
    assert rec["git_commit"] == "deadbee" and rec["recorded_at"]


def test_update_baseline_refuses_to_lower_without_flag(tmp_path):
    p = tmp_path / "b.json"
    p.write_text('{"mock": 0.967}')
    ok, msg = update_baseline(p, _report(tmp_path, (27, 30)))
    assert not ok and "lower than the accepted baseline" in msg
    assert json.loads(p.read_text()) == {"mock": 0.967}
    ok, _ = update_baseline(p, _report(tmp_path, (27, 30)), allow_lower=True)
    assert ok


def test_update_baseline_refuses_below_minimum_experimental_and_error_runs(tmp_path):
    p = tmp_path / "b.json"
    assert not update_baseline(p, _report(tmp_path, (20, 30)))[0]
    assert not update_baseline(p, _report(tmp_path, (30, 30), kind="experimental"))[0]
    assert not update_baseline(p, _report(tmp_path, (30, 30), result="ERROR"))[0]
    assert not p.exists()


# ------------------------------------------------------------------ classifier / Ollama client

def test_mock_variants():
    assert classify_mock("I was charged twice") == "billing"
    assert classify_mock("I was charged twice", rules=MOCK_VARIANTS["broken-billing"]) == "other"
    # The production rules are not modified by the variant.
    assert any(label == "billing" for label, _ in MOCK_VARIANTS["normal"])


def test_mock_reproduces_known_partnership_bug():
    assert classify_mock("Do you have a partnership program for resellers?") == "shipping"


def test_classify_rejects_unknown_mode():
    with pytest.raises(ValueError):
        classify("x", mode="gpt")


def test_payload_is_structured_deterministic_and_restricted():
    p = build_payload("hello", "qwen2.5:3b", "v2")
    assert p["model"] == "qwen2.5:3b" and p["stream"] is False
    assert p["format"]["properties"]["label"]["enum"] == LABELS
    assert p["format"]["required"] == ["label"]
    assert p["options"] == {"temperature": 0, "seed": 42}
    assert "hello" in p["messages"][0]["content"]


def test_prompt_versions_render_ticket_and_keep_json_braces():
    for version in PROMPTS:
        assert "MY TICKET" in render_prompt(version, "MY TICKET")
    assert '{"label": "<category>"}' in render_prompt("v2", "x")
    assert PROMPTS[PRODUCTION_PROMPT_VERSION]["status"] == "production"
    assert PROMPTS["v1"]["status"] == "original"


def test_parse_reply_invalid_json_and_unknown_labels():
    assert parse_reply({"message": {"content": "not json"}}).status == "invalid_response"
    assert parse_reply({"message": {"content": '{"category": "billing"}'}}).label == "error:bad_output"
    p = parse_reply({"message": {"content": '{"label": "refunds"}'}})
    assert p.status == "invalid_response" and p.label == "error:unknown_label:refunds"
    assert parse_reply({"message": {"content": '{"label": 3}'}}).status == "invalid_response"
    assert parse_reply({"message": {"content": '["billing"]'}}).status == "invalid_response"
    assert parse_reply({"message": {"content": '{"label": "account"}'}}).label == "account"


def test_parse_reply_bad_envelope_is_infrastructure_not_a_wrong_answer():
    assert parse_reply({"error": "something"}).status == "infra_error"


def test_model_and_host_selection(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert resolve_model() == DEFAULT_MODEL == "llama3.2:3b"
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    assert resolve_model() == "qwen2.5:3b"
    assert resolve_model("mistral:7b") == "mistral:7b"        # explicit wins over env
    assert resolve_host() == "http://localhost:11434"
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:9999/")
    assert resolve_host() == "http://127.0.0.1:9999"


def test_env_model_is_sent_to_ollama(fake_ollama, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("OLLAMA_HOST", fake_ollama.url)
    assert classify_ollama("charged twice") == "billing"
    assert fake_ollama.requests[-1]["body"]["model"] == "qwen2.5:3b"
    assert fake_ollama.requests[-1]["path"] == "/api/chat"


def test_fake_server_ok_and_latency(fake_ollama):
    fake_ollama.content = '{"label": "shipping"}'
    p = classify_ollama_detailed("where is my parcel", host=fake_ollama.url)
    assert (p.label, p.status) == ("shipping", "ok") and p.latency_ms > 0


def test_fake_server_invalid_json_counts_as_wrong(fake_ollama):
    fake_ollama.content = "I think this is billing"
    p = classify_ollama_detailed("x", host=fake_ollama.url)
    assert p.status == "invalid_response" and p.label == "error:bad_output"


def test_fake_server_unknown_label(fake_ollama):
    fake_ollama.content = '{"label": "sales"}'
    assert classify_ollama_detailed("x", host=fake_ollama.url).label == "error:unknown_label:sales"


@pytest.mark.parametrize("status", [404, 500, 503])
def test_http_errors_are_infrastructure_errors(fake_ollama, status):
    fake_ollama.status = status
    p = classify_ollama_detailed("x", host=fake_ollama.url)
    assert p.status == "infra_error" and f"HTTP {status}" in p.error
    with pytest.raises(OllamaInfraError):
        classify_ollama("x", host=fake_ollama.url)


def test_non_json_http_body_is_infrastructure_error(fake_ollama):
    fake_ollama.raw_body = b"<html>proxy error</html>"
    assert classify_ollama_detailed("x", host=fake_ollama.url).status == "infra_error"


def test_timeout_is_infrastructure_error(fake_ollama):
    fake_ollama.delay = 1.0
    p = classify_ollama_detailed("x", host=fake_ollama.url, timeout=0.2)
    assert p.status == "infra_error" and "timed out" in p.error


def test_connection_refused_is_infrastructure_error(closed_port_url):
    p = classify_ollama_detailed("x", host=closed_port_url, timeout=2)
    assert p.status == "infra_error" and "connection failed" in p.error


def test_check_ollama_preflight(fake_ollama, closed_port_url):
    ok, msg, version = check_ollama(fake_ollama.url, "llama3.2:3b")
    assert ok and version == "fake-0.0"
    ok, msg, _ = check_ollama(fake_ollama.url, "mistral:7b")
    assert not ok and "ollama pull mistral:7b" in msg
    fake_ollama.models = ["llama3.2:latest"]
    assert check_ollama(fake_ollama.url, "llama3.2")[0]
    ok, msg, _ = check_ollama(closed_port_url, "llama3.2:3b", timeout=2)
    assert not ok and "not reachable" in msg


# ------------------------------------------------------------------ runner

def test_mock_run_reproduces_original_result():
    r = run_evaluation(EvalConfig(mode="mock"))
    m = r["metrics"]
    assert (m["correct"], m["total"]) == (29, 30) and r["result"] == "PASS" and r["kind"] == "mock"
    assert [x["id"] for x in r["rows"] if not x["correct"]] == ["t29"]
    assert [x["predicted"] for x in r["rows"] if x["id"] == "t29"] == ["shipping"]


def test_broken_mock_run_is_caught():
    r = run_evaluation(EvalConfig(mode="mock", mock_variant="broken-billing"))
    assert (r["metrics"]["correct"], r["result"], r["kind"]) == (23, "FAIL", "experimental")
    assert r["metrics"]["recall_per_label"]["billing"] == 0
    assert len(r["gates"]["failures"]) == 2 and exit_code_for(r) == 1


def _fake_post(answers):
    """answers: function(text) -> content string, or an Exception instance to raise."""
    def post(url, payload):
        text = payload["messages"][0]["content"]
        a = answers(text)
        if isinstance(a, Exception):
            raise a
        return {"message": {"role": "assistant", "content": a}}
    return post


def _ticket_file(tmp_path, n_per_label=1):
    rows = [{"id": f"{l}{i}", "text": f"ticket about {l} number {i}", "expected": l}
            for l in LABELS for i in range(n_per_label)]
    return write_jsonl(tmp_path / "ds.jsonl", rows)


def test_run_counts_invalid_responses_as_wrong(tmp_path):
    ds = _ticket_file(tmp_path, 2)
    def answer(text):
        if "billing number 0" in text:
            return "garbage"
        label = next(l for l in LABELS if f"about {l}" in text)
        return json.dumps({"label": label})
    r = run_evaluation(EvalConfig(mode="ollama", dataset=str(ds), post=_fake_post(answer),
                                  baseline_files=[str(tmp_path / "none.json")]))
    assert r["metrics"]["correct"] == 9 and r["metrics"]["invalid_responses"] == 1
    assert r["result"] == "PASS" and r["metrics"]["confusion_matrix"]["matrix"]["billing"]["invalid"] == 1


def test_run_with_infrastructure_errors_is_error_not_pass_and_never_uses_mock(tmp_path):
    import urllib.error
    ds = _ticket_file(tmp_path, 2)
    r = run_evaluation(EvalConfig(mode="ollama", dataset=str(ds), retries=0,
                                  post=_fake_post(lambda t: urllib.error.URLError("refused")),
                                  baseline_files=[str(tmp_path / "none.json")]))
    assert r["result"] == "ERROR" and exit_code_for(r) == 2
    assert len(r["rows"]) == run_eval.MAX_CONSECUTIVE_INFRA_ERRORS          # stopped early
    assert all(x["predicted"] == "error:infra" for x in r["rows"])           # no mock fallback
    assert any("not scored as PASS" in e for e in r["errors"])


def test_run_retries_transient_infrastructure_errors(tmp_path):
    ds = _ticket_file(tmp_path, 1)
    calls = {"n": 0}
    def answer(text):
        calls["n"] += 1
        if calls["n"] == 1:
            return TimeoutError("slow")
        return json.dumps({"label": next(l for l in LABELS if f"about {l}" in text)})
    r = run_evaluation(EvalConfig(mode="ollama", dataset=str(ds), retries=1, post=_fake_post(answer),
                                  baseline_files=[str(tmp_path / "none.json")]))
    assert r["result"] == "PASS" and r["metrics"]["correct"] == 5


def test_run_uses_model_specific_baseline(tmp_path):
    ds = _ticket_file(tmp_path, 1)
    b = tmp_path / "b.json"
    b.write_text(json.dumps({"records": {f"ollama/qwen2.5:3b/ds": {"accuracy": 1.0}}}))
    post = _fake_post(lambda t: json.dumps({"label": "other"}))   # 1/5 correct
    r_llama = run_evaluation(EvalConfig(mode="ollama", model="llama3.2:3b", dataset=str(ds), post=post,
                                        baseline_files=[str(b)]))
    r_qwen = run_evaluation(EvalConfig(mode="ollama", model="qwen2.5:3b", dataset=str(ds), post=post,
                                       baseline_files=[str(b)]))
    assert r_llama["gates"]["regression"]["baseline_accuracy"] is None
    assert r_qwen["gates"]["regression"]["baseline_accuracy"] == 1.0


def test_run_on_empty_dataset_is_error(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    r = run_evaluation(EvalConfig(mode="mock", dataset=str(empty)))
    assert r["result"] == "ERROR" and "dataset is empty" in r["errors"][0]


def test_run_with_ollama_down_is_error(closed_port_url):
    r = run_evaluation(EvalConfig(mode="ollama", host=closed_port_url))
    assert r["result"] == "ERROR" and r["rows"] == [] and r["metrics"] is None


def test_experimental_prompt_is_marked_experimental(tmp_path):
    post = _fake_post(lambda t: json.dumps({"label": "other"}))
    r = run_evaluation(EvalConfig(mode="ollama", prompt_version="degraded-swapped",
                                  dataset=str(_ticket_file(tmp_path)), post=post,
                                  baseline_files=[str(tmp_path / "none.json")]))
    assert r["kind"] == "experimental" and r["prompt_version"] == "degraded-swapped"


def test_save_report_writes_files_and_history(tmp_path):
    r = run_evaluation(EvalConfig(mode="mock"))
    out = tmp_path / "exp" / "a.json"
    paths = save_report(r, tmp_path / "results", out)
    assert json.loads(out.read_text())["metrics"]["correct"] == 29
    assert (tmp_path / "results" / "mock.json").exists() and paths[0].name == f"{r['run_id']}.json"
    history = (tmp_path / "results" / "history.jsonl").read_text().splitlines()
    assert json.loads(history[-1])["accuracy"] == 29 / 30


# ------------------------------------------------------------------ CLI exit codes

def _cli(tmp_path, *args):
    b = tmp_path / "baseline.json"
    if not b.exists():
        b.write_text('{"mock": 0.967}')
    return main(["--results-dir", str(tmp_path / "res"), "--baseline-file", str(b), "--quiet", *args])


def test_cli_exit_codes(tmp_path, closed_port_url, capsys):
    assert _cli(tmp_path, "--mode", "mock") == 0
    assert _cli(tmp_path, "--mode", "mock", "--mock-variant", "broken-billing") == 1
    assert _cli(tmp_path, "--mode", "ollama", "--host", closed_port_url) == 2
    assert _cli(tmp_path, "--mode", "mock", "--dataset", str(tmp_path / "missing.jsonl")) == 2
    out = capsys.readouterr().out
    assert "RESULT: PASS" in out and "RESULT: FAIL" in out and "RESULT: ERROR" in out


def test_cli_update_baseline_refuses_broken_run(tmp_path):
    assert _cli(tmp_path, "--mode", "mock", "--mock-variant", "broken-billing", "--update-baseline") == 1
    assert json.loads((tmp_path / "baseline.json").read_text()) == {"mock": 0.967}
    assert _cli(tmp_path, "--mode", "mock", "--update-baseline") == 1    # 0.9667 < legacy 0.967
    assert _cli(tmp_path, "--mode", "mock", "--update-baseline", "--allow-lower-baseline") == 0
    assert json.loads((tmp_path / "baseline.json").read_text())["records"]["mock/golden"]["correct"] == 29


def test_cli_real_process_exit_codes(tmp_path):
    """Runs the script as CI does and checks the real process exit code."""
    base = [sys.executable, str(ROOT / "src" / "run_eval.py"), "--results-dir", str(tmp_path)]
    ok = subprocess.run(base + ["--mode", "mock"], capture_output=True, text=True, cwd=ROOT)
    bad = subprocess.run(base + ["--mode", "mock", "--mock-variant", "broken-billing"],
                         capture_output=True, text=True, cwd=ROOT)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert bad.returncode == 1 and "accuracy 0.767 is below the minimum 0.80" in bad.stdout
