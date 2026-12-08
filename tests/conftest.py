import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


class FakeOllama:
    """A tiny local HTTP server that answers like Ollama. Behaviour is configurable:
    content (str returned as message.content), status (HTTP code), delay (seconds),
    raw_body (bytes sent verbatim), models (names listed by /api/tags)."""

    def __init__(self):
        self.content = '{"label": "billing"}'
        self.status = 200
        self.delay = 0.0
        self.raw_body = None
        self.models = ["llama3.2:3b", "qwen2.5:3b"]
        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code, body: bytes):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/version":
                    self._send(200, b'{"version": "fake-0.0"}')
                elif self.path == "/api/tags":
                    self._send(200, json.dumps({"models": [{"name": m, "model": m} for m in fake.models]}).encode())
                else:
                    self._send(404, b"{}")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append({"path": self.path, "body": body})
                if fake.delay:
                    time.sleep(fake.delay)
                if fake.raw_body is not None:
                    return self._send(fake.status, fake.raw_body)
                if fake.status != 200:
                    return self._send(fake.status, b'{"error": "boom"}')
                reply = {"model": body["model"], "message": {"role": "assistant", "content": fake.content}, "done": True}
                self._send(200, json.dumps(reply).encode())

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_ollama():
    server = FakeOllama()
    yield server
    server.close()


@pytest.fixture
def closed_port_url():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"
