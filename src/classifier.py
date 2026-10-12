"""The LLM feature under test: classify a customer support ticket into one label.

Two backends share one function, classify(text, mode):
  - "mock":   a keyword rule set. Free, offline, deterministic. It stands in for
              the model so the harness and CI can run without an API key.
  - "ollama": the real feature, a free open-source LLM (Llama 3.2 by default)
              running on your own machine through Ollama.
"""

import json
import os
import urllib.request

LABELS = ["billing", "technical", "account", "shipping", "other"]

# The prompt is part of the feature. Changing it is exactly the kind of edit
# the eval harness is meant to check.
PROMPT = """You are a customer support triage assistant.
Classify the ticket into exactly one category:
- billing: payments, charges, refunds, invoices, prices, discounts
- technical: bugs, errors, crashes, slowness, features not working
- account: login, password, profile, account settings, users, deleting an account
- shipping: deliveries, tracking, damaged or wrong items, delivery addresses
- other: anything else (feedback, compliments, general questions)

Ticket:
{ticket}"""

# Mock backend: the first rule whose keyword appears in the ticket wins.
MOCK_RULES = [
    ("billing", ["charge", "refund", "invoice", "payment", "price", "discount", "money", "vat"]),
    ("shipping", ["package", "tracking", "ship", "deliver", "arrived", "order"]),
    ("account", ["password", "login", "email address", "account", "two-factor", "user"]),
    ("technical", ["crash", "error", "blank", "sync", "not showing", "slow", "bug"]),
]

# Free, open model served locally by Ollama (https://ollama.com). No API key, no cost.
DEFAULT_MODEL = "llama3.2"
DEFAULT_HOST = "http://localhost:11434"


def classify_mock(text: str) -> str:
    lowered = text.lower()
    for label, keywords in MOCK_RULES:
        if any(k in lowered for k in keywords):
            return label
    return "other"


def _post_json(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def classify_ollama(text: str, post=_post_json) -> str:
    host = os.environ.get("OLLAMA_HOST", DEFAULT_HOST).rstrip("/")
    reply = post(
        f"{host}/api/chat",
        {
            "model": os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL),
            "messages": [{"role": "user", "content": PROMPT.format(ticket=text)}],
            "stream": False,
            # Structured output: the reply must be JSON with a label from LABELS.
            "format": {
                "type": "object",
                "properties": {"label": {"type": "string", "enum": LABELS}},
                "required": ["label"],
            },
            # Temperature 0 and a fixed seed make runs as repeatable as possible.
            "options": {"temperature": 0, "seed": 42},
        },
    )
    try:
        label = json.loads(reply["message"]["content"])["label"]
    except (KeyError, TypeError, json.JSONDecodeError):
        # Unparseable output counts as a wrong answer, not a crash.
        return "error:bad_output"
    return label if label in LABELS else f"error:unknown_label:{label}"


def classify(text: str, mode: str = "mock") -> str:
    if mode == "mock":
        return classify_mock(text)
    if mode == "ollama":
        return classify_ollama(text)
    raise ValueError(f"unknown mode: {mode}")
