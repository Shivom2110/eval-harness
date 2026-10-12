"""Unit tests for the harness itself (scoring, gates, parsing). No API key needed."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from classifier import LABELS, classify_mock, classify_ollama  # noqa: E402
from run_eval import check_gates, load_dataset, score  # noqa: E402


def test_dataset_is_valid():
    rows = load_dataset()
    assert len(rows) == 30
    assert len({r["id"] for r in rows}) == 30, "ids must be unique"
    assert all(r["expected"] in LABELS for r in rows)


def test_score_counts_correctly():
    rows = [
        {"expected": "billing", "predicted": "billing"},
        {"expected": "billing", "predicted": "other"},
        {"expected": "shipping", "predicted": "shipping"},
        {"expected": "other", "predicted": "other"},
    ]
    m = score(rows)
    assert m["correct"] == 3
    assert m["accuracy"] == 0.75
    assert m["recall_per_label"]["billing"] == 0.5
    assert m["recall_per_label"]["technical"] is None


def test_gates():
    assert check_gates(0.90, 0.90) == []
    assert check_gates(0.87, 0.90) == []           # one ticket flipped: allowed
    assert len(check_gates(0.83, 0.90)) == 1       # two flipped: regression
    assert len(check_gates(0.70, None)) == 1       # below the minimum
    assert len(check_gates(0.70, 0.90)) == 2       # both gates fail


def test_mock_classifier():
    assert classify_mock("I was charged twice") == "billing"
    assert classify_mock("hello there") == "other"


def fake_post(reply_content):
    """Stands in for the HTTP call to Ollama and records the request it was sent."""
    sent = {}

    def post(url, payload):
        sent["url"], sent["payload"] = url, payload
        return {"message": {"role": "assistant", "content": reply_content}, "done": True}

    return post, sent


def test_ollama_backend_parses_label():
    post, sent = fake_post(json.dumps({"label": "shipping"}))
    assert classify_ollama("Where is my package?", post=post) == "shipping"
    assert sent["url"].endswith("/api/chat")
    assert sent["payload"]["format"]["properties"]["label"]["enum"] == LABELS
    assert sent["payload"]["options"]["temperature"] == 0
    assert "Where is my package?" in sent["payload"]["messages"][0]["content"]


def test_bad_model_output_is_counted_as_wrong_not_a_crash():
    post, _ = fake_post("sorry, I can't help with that")
    assert classify_ollama("anything", post=post) == "error:bad_output"
    post, _ = fake_post(json.dumps({"label": "refunds"}))
    assert classify_ollama("anything", post=post).startswith("error:unknown_label")


def test_ollama_backend_over_real_http(monkeypatch):
    """Runs the real HTTP code against a tiny local server that answers like Ollama."""

    class FakeOllama(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/api/chat" and body["stream"] is False
            reply = {"message": {"role": "assistant", "content": '{"label": "billing"}'}, "done": True}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{server.server_port}")
    try:
        assert classify_ollama("I was charged twice") == "billing"
    finally:
        server.shutdown()
