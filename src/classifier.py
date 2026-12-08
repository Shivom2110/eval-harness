"""The LLM feature under test: classify a customer support ticket into one label.

Two backends share one function, classify(text, mode):
  - "mock":   a keyword rule set. Free, offline, deterministic. It stands in for
              the model so the harness and CI can run without an API key.
  - "ollama": the real feature, a free open-source LLM (Llama 3.2 3B by default)
              running on your own machine through Ollama.

Outcomes of a real-model call are kept apart:
  - status "ok":               a valid label came back (it may still be wrong)
  - status "invalid_response": the model answered, but not with valid JSON or with
                               a label outside LABELS. This counts as a wrong answer.
  - status "infra_error":      Ollama could not be reached, timed out, or returned an
                               HTTP error. This is NOT a model mistake. A run that has one
                               is reported as ERROR and is never scored as PASS, and it
                               is never replaced with mock predictions.
"""

import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from http.client import HTTPException
from typing import Callable, Optional

from prompts import PROMPT_V1, PRODUCTION_PROMPT_VERSION, render_prompt

LABELS = ["billing", "technical", "account", "shipping", "other"]

# Kept for backward compatibility: the original prompt text.
PROMPT = PROMPT_V1

# Mock backend: the first rule whose keyword appears in the ticket wins.
MOCK_RULES = [
    ("billing", ["charge", "refund", "invoice", "payment", "price", "discount", "money", "vat"]),
    ("shipping", ["package", "tracking", "ship", "deliver", "arrived", "order"]),
    ("account", ["password", "login", "email address", "account", "two-factor", "user"]),
    ("technical", ["crash", "error", "blank", "sync", "not showing", "slow", "bug"]),
]

# Controlled regression demo: the same rules with the billing rule removed.
# Selected with --mock-variant broken-billing. The production rules above are never edited.
MOCK_VARIANTS = {
    "normal": MOCK_RULES,
    "broken-billing": [rule for rule in MOCK_RULES if rule[0] != "billing"],
}

# Free, open model served locally by Ollama (https://ollama.com). No API key, no cost.
DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_TIMEOUT = 120  # seconds per request
SEED = 42
TEMPERATURE = 0


class OllamaInfraError(RuntimeError):
    """Ollama was unreachable, timed out, or returned an HTTP or protocol error."""


@dataclass
class Prediction:
    label: str                 # a label from LABELS, or "error:..." when not valid
    status: str                # "ok" | "invalid_response" | "infra_error"
    latency_ms: float = 0.0
    raw: Optional[str] = None  # raw model content (truncated), for debugging
    error: Optional[str] = None

    def to_dict(self):
        return asdict(self)


def classify_mock(text: str, rules=None) -> str:
    lowered = text.lower()
    for label, keywords in (MOCK_RULES if rules is None else rules):
        if any(k in lowered for k in keywords):
            return label
    return "other"


def resolve_host(host: Optional[str] = None) -> str:
    host = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).strip().rstrip("/")
    if "://" not in host:
        host = "http://" + host
    return host


def resolve_model(model: Optional[str] = None) -> str:
    return model or os.environ.get("OLLAMA_MODEL") or DEFAULT_MODEL


def _post_json(url: str, payload: dict, timeout: float = DEFAULT_TIMEOUT) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _get_json(url: str, timeout: float = 5) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def build_payload(text: str, model: str, prompt_version: str) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": render_prompt(prompt_version, text)}],
        "stream": False,
        # Structured output: the reply must be JSON with a label from LABELS.
        "format": {
            "type": "object",
            "properties": {"label": {"type": "string", "enum": LABELS}},
            "required": ["label"],
        },
        # Temperature 0 and a fixed seed make runs as repeatable as possible.
        "options": {"temperature": TEMPERATURE, "seed": SEED},
    }


def parse_reply(reply) -> Prediction:
    """Turn an Ollama /api/chat response body into a Prediction (without latency)."""
    try:
        content = reply["message"]["content"]
    except (KeyError, TypeError):
        # The server answered, but not in Ollama's envelope: a protocol problem.
        return Prediction("error:bad_envelope", "infra_error", error="response has no message.content")
    raw = content[:500] if isinstance(content, str) else repr(content)[:500]
    try:
        label = json.loads(content)["label"]
    except (KeyError, TypeError, json.JSONDecodeError):
        # Unparseable output counts as a wrong answer, not a crash.
        return Prediction("error:bad_output", "invalid_response", raw=raw, error="reply is not JSON with a 'label' key")
    if not isinstance(label, str) or label not in LABELS:
        return Prediction(f"error:unknown_label:{label}", "invalid_response", raw=raw,
                          error=f"label {label!r} is not one of {LABELS}")
    return Prediction(label, "ok", raw=raw)


def classify_ollama_detailed(
    text: str,
    model: Optional[str] = None,
    host: Optional[str] = None,
    prompt_version: str = PRODUCTION_PROMPT_VERSION,
    timeout: float = DEFAULT_TIMEOUT,
    post: Optional[Callable[[str, dict], dict]] = None,
) -> Prediction:
    """Classify one ticket with a real model. Never raises for network or model problems."""
    url = f"{resolve_host(host)}/api/chat"
    payload = build_payload(text, resolve_model(model), prompt_version)
    send = post or (lambda u, p: _post_json(u, p, timeout=timeout))
    start = time.perf_counter()
    try:
        reply = send(url, payload)
    except urllib.error.HTTPError as e:  # must come before URLError (it is a subclass)
        detail = ""
        try:
            detail = e.read().decode(errors="replace")[:300]
        except Exception:
            pass
        return Prediction("error:infra", "infra_error", (time.perf_counter() - start) * 1000,
                          error=f"HTTP {e.code} from Ollama: {detail}".strip())
    except (TimeoutError, socket.timeout) as e:
        return Prediction("error:infra", "infra_error", (time.perf_counter() - start) * 1000,
                          error=f"timed out after {timeout}s: {e}")
    except urllib.error.URLError as e:
        kind = "timed out" if isinstance(e.reason, (TimeoutError, socket.timeout)) else "connection failed"
        return Prediction("error:infra", "infra_error", (time.perf_counter() - start) * 1000,
                          error=f"{kind}: {e.reason}")
    except (ConnectionError, HTTPException, OSError) as e:
        return Prediction("error:infra", "infra_error", (time.perf_counter() - start) * 1000,
                          error=f"connection failed: {e}")
    except (json.JSONDecodeError, ValueError) as e:
        return Prediction("error:infra", "infra_error", (time.perf_counter() - start) * 1000,
                          error=f"Ollama returned a non-JSON HTTP body: {e}")
    latency_ms = (time.perf_counter() - start) * 1000
    prediction = parse_reply(reply)
    prediction.latency_ms = latency_ms
    return prediction


def classify_ollama(text: str, post=None, model=None, host=None,
                    prompt_version: str = PRODUCTION_PROMPT_VERSION) -> str:
    """Original simple interface: returns a label or an 'error:...' string.

    Infrastructure failures raise OllamaInfraError instead of being scored as wrong answers.
    """
    prediction = classify_ollama_detailed(text, model=model, host=host,
                                          prompt_version=prompt_version, post=post)
    if prediction.status == "infra_error":
        raise OllamaInfraError(prediction.error)
    return prediction.label


def check_ollama(host: Optional[str] = None, model: Optional[str] = None, timeout: float = 5):
    """Preflight check. Returns (ok, message, version)."""
    host = resolve_host(host)
    model = resolve_model(model)
    try:
        version = _get_json(f"{host}/api/version", timeout=timeout).get("version")
        tags = _get_json(f"{host}/api/tags", timeout=timeout)
    except Exception as e:  # any failure here means "not usable"
        return False, f"Ollama is not reachable at {host} ({e}). Start it with: ollama serve", None
    names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
    wanted = {model, f"{model}:latest"} if ":" not in model else {model}
    if not names & wanted:
        return False, f"Model '{model}' is not pulled. Run: ollama pull {model}", version
    return True, f"Ollama {version} at {host}, model {model} available", version


def classify(text: str, mode: str = "mock") -> str:
    if mode == "mock":
        return classify_mock(text)
    if mode == "ollama":
        return classify_ollama(text)
    raise ValueError(f"unknown mode: {mode}")
