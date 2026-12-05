"""Versioned prompts for the ticket classifier.

Every prompt has a version id and a status:
  - "original":     the prompt the project started with (kept verbatim for reproducibility)
  - "candidate":    a prompt tried during development on the dev split and not adopted
  - "production":   the prompt the feature ships with (PRODUCTION_PROMPT_VERSION)
  - "experimental": prompts used only in controlled experiments, never shipped

Prompts use the placeholder {ticket}. It is filled with str.replace, not str.format,
so prompts may contain literal JSON braces.
"""

import hashlib

# v1: the original prompt, unchanged from the first commit.
PROMPT_V1 = """You are a customer support triage assistant.
Classify the ticket into exactly one category:
- billing: payments, charges, refunds, invoices, prices, discounts
- technical: bugs, errors, crashes, slowness, features not working
- account: login, password, profile, account settings, users, deleting an account
- shipping: deliveries, tracking, damaged or wrong items, delivery addresses
- other: anything else (feedback, compliments, general questions)

Ticket:
{ticket}"""

# v2: clearer definitions plus explicit rules for overlapping vocabulary.
# Written from the labeling policy (data/LABELING_POLICY.md), not tuned on held-out tickets.
PROMPT_V2 = """You are a customer support triage assistant. Read the customer's ticket and decide which ONE team must act to resolve the customer's main request.

Categories:
- billing: money and pricing. Charges, double charges, refunds, invoices and receipts, payment methods, failed or declined payments, the price of plans, discounts and coupons, taxes, renewals and trials that charged the customer.
- technical: the product, app, website or API is malfunctioning. Bugs, error messages, crashes, freezes, slowness, pages not loading, features or integrations not working as designed. Choose technical even when the broken feature is a payment, login or shipping page.
- account: the customer's identity and access. Login, passwords, two-factor authentication, locked or compromised accounts, verification, profile details, usernames and email addresses, team members and user permissions, account ownership, deactivating or deleting an account, personal data requests.
- shipping: physical orders and delivery. Delivery times and status, tracking, couriers, customs, delivery addresses and instructions, missing, damaged or wrong items, returns and exchanges of physical goods.
- other: everything else. Compliments, feedback, feature suggestions, general questions about the company or its products, partnerships, jobs, press.

Rules:
1. Choose the category of the customer's main request, not the category of words that merely appear in the ticket.
2. If something on the website or app is broken or shows an error, choose technical, even if it is about payments, logins or orders.
3. If the customer wants money back or disputes an amount, choose billing, even if an order or delivery is mentioned.
4. Ignore spelling mistakes and informal language.

Ticket:
\"\"\"
{ticket}
\"\"\"

Respond with JSON only, in the form {"label": "<category>"}."""

# v2b: v2 with the rules rewritten after dev-split error analysis. On dev, Qwen 2.5 read
# v2's rule 3 ("...even if an order or delivery is mentioned") as "orders are billing"
# and mislabelled 7 of 8 dev shipping tickets. v2b gives shipping its own rule and
# states the money rule narrowly. Tuned on the dev split only. Still hurt Qwen on dev
# (shipping -> account), so it was not adopted.
PROMPT_V2B = """You are a customer support triage assistant. Classify the ticket by the ONE team that must act on the customer's main request.

Categories:
- billing: money and pricing. Charges, double charges, refunds, invoices and receipts, payment methods, failed or declined payments, the price of plans, discounts and coupons, taxes, renewals and trials that charged the customer.
- technical: the product, app, website or API is malfunctioning. Bugs, error messages, crashes, freezes, slowness, pages not loading, features or integrations not working as designed.
- account: the customer's identity and access. Login, passwords, two-factor authentication, locked or compromised accounts, verification, profile details, usernames and email addresses, team members and user permissions, account ownership, deactivating or deleting an account, personal data requests.
- shipping: physical orders and their delivery. Where an order is, delivery times, tracking, couriers, customs, delivery addresses and instructions, items that are missing, damaged or wrong, returns and exchanges of physical goods.
- other: everything else. Compliments, feedback, feature suggestions, general questions about the company or its products, partnerships, jobs, press.

Rules:
1. Decide by the customer's main request, not by individual words in the ticket.
2. A malfunction of the website, app or API (an error, a page that will not load, a feature that does nothing) is technical, even on a payment, login or checkout page.
3. A question about where an order is, how it will be delivered, or the condition of delivered items is shipping.
4. A request for money back, or a dispute about an amount charged, is billing.
5. Ignore spelling mistakes and informal language.

Ticket:
<ticket>
{ticket}
</ticket>

Answer with a JSON object {"label": "..."} where the label is one of: billing, technical, account, shipping, other."""

# v3 (production): the original one-line category style, with each list widened
# and the tie-break rules from data/LABELING_POLICY.md added. Chosen on the expanded
# dev split (both models combined) after v2 and v2b hurt Qwen 2.5. The held-out test
# split and the golden set were not used to choose it.
PROMPT_V3 = """You are a customer support triage assistant.
Classify the ticket into exactly one category:
- billing: payments, charges, refunds, invoices, prices, discounts, taxes, coupons
- technical: bugs, errors, crashes, slowness, pages or features not working
- account: login, password, two-factor, profile, account settings, users and permissions, deleting an account, personal data
- shipping: orders in transit, deliveries, tracking, couriers, customs, damaged, missing or wrong items, returns, delivery addresses
- other: anything else (feedback, compliments, feature suggestions, general questions, partnerships, jobs, press)

Rules:
1. Decide by the customer's main request, not by individual words.
2. If a website, app or API feature is broken or shows an error, choose technical, even on a payment or login page.
3. If the customer asks for money back or disputes an amount charged, choose billing.
4. Ignore spelling mistakes and informal language.

Ticket:
{ticket}"""

# Experimental degradation 1: someone "simplifies" the prompt and drops the
# category list. The JSON schema still forces one of the five labels.
PROMPT_DEGRADED_NO_DEFINITIONS = """Label this message.

{ticket}"""

# Experimental degradation 2: a copy-paste bug that attaches each definition to the
# wrong category name (the descriptions are rotated by one position).
PROMPT_DEGRADED_SWAPPED = """You are a customer support triage assistant.
Classify the ticket into exactly one category:
- billing: bugs, errors, crashes, slowness, features not working
- technical: login, password, profile, account settings, users, deleting an account
- account: deliveries, tracking, damaged or wrong items, delivery addresses
- shipping: anything else (feedback, compliments, general questions)
- other: payments, charges, refunds, invoices, prices, discounts

Ticket:
{ticket}"""

PROMPTS = {
    "v1": {"text": PROMPT_V1, "status": "original",
           "description": "Original prompt from the first commit"},
    "v2": {"text": PROMPT_V2, "status": "candidate",
           "description": "Category definitions plus rules for overlapping words (rejected on dev: hurt Qwen)"},
    "v2b": {"text": PROMPT_V2B, "status": "candidate",
            "description": "v2 with rewritten rules (rejected on dev: hurt Qwen)"},
    "v3": {"text": PROMPT_V3, "status": "production",
           "description": "Widened one-line categories plus tie-break rules, chosen on dev"},
    "degraded-no-definitions": {"text": PROMPT_DEGRADED_NO_DEFINITIONS, "status": "experimental",
                                "description": "Experiment: category list removed"},
    "degraded-swapped": {"text": PROMPT_DEGRADED_SWAPPED, "status": "experimental",
                         "description": "Experiment: definitions attached to the wrong labels"},
}

# The prompt the feature ships with. Changing this is a change to the feature and
# must pass the regression gate like any other change.
PRODUCTION_PROMPT_VERSION = "v3"


def get_prompt(version: str) -> str:
    if version not in PROMPTS:
        raise ValueError(f"unknown prompt version: {version!r} (known: {', '.join(PROMPTS)})")
    return PROMPTS[version]["text"]


def render_prompt(version: str, ticket: str) -> str:
    return get_prompt(version).replace("{ticket}", ticket)


def prompt_sha256(version: str) -> str:
    return hashlib.sha256(get_prompt(version).encode()).hexdigest()
