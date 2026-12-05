# Evaluation report

Every number below was measured on 2026-12-05 (UTC) on a MacBook Air M2 (macOS 15, arm64), with Python 3.12.1, Ollama 0.40.21, `llama3.2:3b` and `qwen2.5:3b`. Settings: temperature 0, seed 42, structured JSON output restricted to the five labels, one untimed warm-up request per run, a 120 s timeout and one retry for infrastructure errors.

The raw result file for each experiment is in `experiments/results/<experiment>.json`. To reproduce them all, run `bash experiments/run_all.sh`. Each result file records the git commit the code was based on (`8276e8f`, the original commit), because the runs were made on uncommitted working-tree changes.

**No run had an invalid model response or an infrastructure error.** Every real-model run returned a valid label for every ticket.

## 1. Original claims reproduced

| Experiment | Accuracy | Billing recall | Gates | Exit |
|---|---|---|---|---|
| **A** mock classifier, golden | **29/30 = 0.967** | 1.00 | PASS | 0 |
| **B** mock with the billing rule disabled (`--mock-variant broken-billing`) | **23/30 = 0.767** | **0.00** | minimum FAIL, regression FAIL | **1** |

Both match the original README exactly. In A the only miss is t29 ("partner**ship** program"), labelled `shipping`. In B the billing tickets fall through to `other` (or to `account` for t05, "…money from my **account**"). B runs a copy of the rules with the billing rule removed, so production code is never edited.

## 2. Prompt experiments on Llama 3.2 3B (golden, 30 tickets)

| Experiment | Prompt | Accuracy | Misses |
|---|---|---|---|
| **C** original prompt | `v1` | **27/30 = 0.900** | t03, t06 (billing → account), t28 (other → account) |
| **D2** first improved prompt | `v2` (definitions + rules) | **28/30 = 0.933** | t03, t06 |
| **D** production prompt | `v3` | **26/30 = 0.867** | t03, t06, t13 (account → technical), t28 |
| **R** production prompt, run again | `v3` | 26/30 = 0.867 | the same 4 tickets, **identical predictions** |

### How the production prompt was chosen (and why it isn't the best on golden)

The prompts were compared on the **dev split of the expanded set only** (40 tickets). The held-out test split and the golden set were not used.

| Dev split (40) | v1 | v2 | v2b | v3 |
|---|---|---|---|---|
| Llama 3.2 3B | 38 | 39 | **40** | 39 |
| Qwen 2.5 3B | 36 | **31** | 33 | **37** |
| Both models | 74 | 70 | 73 | **76** |

`v2` (long definitions and rules) helped Llama but made Qwen get all 8 dev shipping tickets wrong (recall 0.00), 6 of them labelled `billing`. `v2b` rewrote the rules and Qwen still got 7 of 8 wrong, now 6 of them `account`. Removing the JSON-schema constraint gave the same answers, so this was the model's own judgment, not a decoding artifact. `v3` returns to the original one-line style, widens the keyword lists and adds four tie-break rules. It had the best combined dev score, so it was frozen as production **before** the held-out runs.

**Honest outcome:** on unseen data, v3 is **not better** than the original v1:

| | v1 | v3 |
|---|---|---|
| Llama, golden | 27/30 | 26/30 |
| Llama, held-out test | 56/60 | 55/60 |
| Qwen, golden | 29/30 | 28/30 |
| Qwen, held-out test | 51/60 | 51/60 |

Each difference is 0 or 1 ticket, which is within what this dataset size can resolve (one ticket is 3.3 pp on golden and 1.7 pp on test). The dev gain (+2 tickets of 80) did not generalise. It is a small example of overfitting a prompt to a small dev set. We did **not** switch back to v1 after seeing these numbers, because that would tune on the held-out set. A follow-up should collect fresh tickets and decide between v1 and v3 on them. Both prompts pass every gate on every dataset.

## 3. Regression detection with degraded prompts (Experiment E)

Each run was gated against the accepted baseline of the same model on the same dataset.

| Experiment | Model | Prompt | Accuracy | Baseline | Change | Result | Exit |
|---|---|---|---|---|---|---|---|
| **E1** category list removed | Llama | `degraded-no-definitions` | **17/30 = 0.567** | 0.867 | −30.0 pp | **FAIL** (both gates) | 1 |
| **E2** definitions attached to wrong labels | Llama | `degraded-swapped` | **7/30 = 0.233** | 0.867 | −63.3 pp | **FAIL** (both gates) | 1 |
| **E1-Q** category list removed | Qwen | `degraded-no-definitions` | **21/30 = 0.700** | 0.933 | −23.3 pp | **FAIL** (both gates) | 1 |

Both degradations were caught on the first attempt, so no second design was needed. Recall shows *where* the damage happened. Without definitions, `other` recall fell to **0.00** for both models. Llama sent those tickets to `shipping` and `technical`, and Qwen sent all 6 to `shipping`. Llama's `account` recall also fell to 0.17 (5 tickets to `technical`). With swapped definitions the model **followed the wrong definitions faithfully**: technical → billing (5), account → technical (5), shipping → account (5). Recall was 0.17 for every label except billing (0.50).

The structured-output schema still forced a valid label every time (0 invalid responses), so these are genuine classification failures, not parsing failures.

## 4. Model comparison: Llama 3.2 3B vs Qwen 2.5 3B

Same prompt (production `v3`), settings, datasets and scoring. Each model has its own baseline.

| Dataset | Model | Accuracy | billing | technical | account | shipping | other | Avg latency | Runtime |
|---|---|---|---|---|---|---|---|---|---|
| golden (30) | Llama 3.2 3B | 26/30 = **0.867** | 0.67 | 1.00 | 0.83 | 1.00 | 0.83 | 982 ms | 29.5 s |
| golden (30) | Qwen 2.5 3B | 28/30 = **0.933** | 1.00 | 1.00 | 1.00 | 0.67 | 1.00 | 812 ms | 24.4 s |
| expanded test (60) | Llama 3.2 3B | 55/60 = **0.917** | 0.92 | 1.00 | 0.83 | 1.00 | 0.83 | 996 ms | 59.7 s |
| expanded test (60) | Qwen 2.5 3B | 51/60 = **0.850** | 1.00 | 0.92 | 1.00 | **0.42** | 0.92 | 763 ms | 45.8 s |

With the original `v1` prompt: Llama 27/30 golden and 56/60 test; Qwen 29/30 golden and 51/60 test.

**Which is better?** It depends on the dataset, and the margins are small:

- On the **original golden set** Qwen leads by 2 tickets.
- On the **larger held-out set**, which has more ambiguous, informal and misleading-keyword tickets, Llama leads by 4 tickets. That is the larger and more varied sample, so it is the more informative result. **Llama 3.2 3B is the better default for this task.** Its errors are spread out and its shipping recall is perfect.
- **Qwen's weakness is systematic:** it labels shipping tickets `technical` or `account` (shipping recall 0.42 on test, and as low as 0.00 on dev with prompt v2). It is very sensitive to prompt wording on this label.
- **Qwen is about 20 % faster** (763–812 ms against 982–996 ms per ticket on the M2). The models are about the same size on disk (1.9 GB and 2.0 GB).
- Neither model produced an invalid response.

Llama's recurring golden misses are t03 ("update the **payment method**" → account) and t06 ("student **discount** on the annual plan" → account). Both are billing questions phrased around the customer's plan or account.

## 5. Expanded dataset

`data/expanded.jsonl`: 100 tickets, 20 per label. Includes typos, informal language, multi-sentence tickets, overlapping vocabulary, misleading keywords, edge cases and complaints. It has a fixed 40 dev / 60 test split. Labels follow `data/LABELING_POLICY.md`. **The set is AI-assisted and has not yet had independent human label review.**

| Held-out test (60) | Accuracy | Result |
|---|---|---|
| Mock keyword rules | 38/60 = **0.633** | **FAIL** (below 0.80) |
| Llama 3.2 3B, v1 | 56/60 = 0.933 | PASS |
| Llama 3.2 3B, v3 | 55/60 = 0.917 | PASS |
| Qwen 2.5 3B, v1 | 51/60 = 0.850 | PASS |
| Qwen 2.5 3B, v3 | 51/60 = 0.850 | PASS |

The keyword mock collapses on realistic wording (technical recall 0.08), which is the point of the harder set. The LLMs hold up. The mock's 0.633 cannot become an expanded-set baseline: the harness refuses baselines below 0.80. So the mock is only gated on the original golden set.

## 6. Accepted baselines (`baseline.json`)

| Key | Accuracy | Recorded from |
|---|---|---|
| `mock/golden` | 29/30 = 0.9667 | Mock run (migrated from the original `"mock": 0.967`, which is kept for compatibility) |
| `ollama/llama3.2:3b/golden` | 26/30 = 0.8667 | Production prompt v3 |
| `ollama/qwen2.5:3b/golden` | 28/30 = 0.9333 | Production prompt v3 |
| `ollama/llama3.2:3b/expanded-test` | 55/60 = 0.9167 | Production prompt v3 |
| `ollama/qwen2.5:3b/expanded-test` | 51/60 = 0.8500 | Production prompt v3 |

Each record stores the dataset content hash, the prompt hash, the time and the commit.

## 7. Limitations of these measurements

- **Small samples.** 30 and 60 tickets. One ticket is 3.3 or 1.7 pp. Differences of one or two tickets are not meaningful.
- **One run per configuration.** The determinism check (R) shows the runs repeat exactly on this machine. That is not the same as measuring sampling variance.
- **Hardware-dependent outputs.** Baselines were recorded on Apple Silicon (Metal). The GitHub Actions runner is a CPU-only Linux machine, where numerical differences can flip borderline tickets. The 0.05 drop tolerance absorbs one golden ticket. A larger drift on CI should be investigated before any baseline is changed.
- **Latency** is local M2 wall-clock time per request after warm-up. It varies with machine load and is not comparable across machines.
- **Expanded labels** are AI-assisted and await human review.
