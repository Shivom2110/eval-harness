# Labeling policy

Every ticket gets exactly **one** label: the team that must act to resolve the customer's **main request**. Choose by what the customer needs done, not by which words appear in the ticket.

| Label | Use when the main request is about… |
|---|---|
| `billing` | Money or pricing. Charges, double charges, refunds, invoices and receipts, payment methods, declined payments, plan prices, discounts and coupons, taxes, trials or renewals that charged the customer. |
| `technical` | The product, app, website or API is malfunctioning. Bugs, error messages, crashes, freezes, slowness, pages that don't load, features or integrations that don't work as designed. |
| `account` | The customer's identity and access. Login, passwords, 2FA, locked or compromised accounts, verification, profile fields, usernames and email addresses, team members, seats and permissions, ownership, deactivation or deletion, personal-data (GDPR) requests. |
| `shipping` | Physical orders and delivery. Delivery time and status, tracking, couriers, customs, delivery addresses and instructions, missing, damaged or wrong items, returns and exchanges of physical goods. |
| `other` | Everything else. Compliments, feedback, feature suggestions, general company or product questions, partnerships, sponsorships, affiliates, jobs, press. |

## Tie-break rules for ambiguous tickets

1. **Broken software → `technical`**, even when the broken thing is a payment page, a login link, an invoice generator or a shipping calculator (e035, e025, e037, e033). If the customer simply can't get into *their own* account (wrong password, locked out, lost 2FA, verification email missing), it is `account`.
2. **Money back or a disputed amount → `billing`**, even if an order or delivery is mentioned (e013, e017).
3. **Physical return or exchange with no money request → `shipping`** (e071).
4. **Deleting an account or data → `account`**, even if a membership is also cancelled (e048).
5. **Seat or user limits → `account`**. **Price of a plan → `billing`**. **Feature comparison of plans with no price → `other`** (e060, e090).
6. **A delivery cost question that is mainly about delivery → `shipping`** (e079).
7. **A typo on the website is not a malfunction → `other`** (e094).
8. **Misleading keywords don't decide the label.** "partnership", "charger", "accountant", "commission", "orders" in an API error, and so on.

## Status of the labels

The 30-ticket `golden.jsonl` came from the original project author. The 100-ticket `expanded.jsonl` was **AI-assisted**: drafted with an AI coding assistant following this policy. **It has not yet been reviewed by an independent human annotator.** Before it is used for any claim beyond this course project, two people should label it independently and resolve disagreements. The tickets tagged `ambiguous` are the most likely to change.

## Splits

`expanded.jsonl` has a fixed `split` field: in each label, the first 8 tickets are `dev` (40 in total) and the other 12 are `test` (60 in total). Prompt design and selection use **only** `dev`. `test` is held out and is evaluated only after the prompt is frozen.

## Tags

`clear`, `ambiguous`, `typo`, `informal`, `multi_sentence`, `overlap` (vocabulary from another category), `misleading_keyword`, `edge_case`, `complaint`. A ticket can have several tags.
