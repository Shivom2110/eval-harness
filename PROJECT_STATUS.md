# Project status

## 1. Initial audit (2026-12-04, before any changes on `shaan-final-implementation`)

**Repository:** `https://github.com/Shivom2110/eval-harness` (remote `origin`)
**Starting point:** `main` @ `8276e8f` ("Eval harness for an LLM ticket classifier with CI regression gate"), the only commit and the only remote branch.
**Working branch:** `shaan-final-implementation`, created locally from `main`. There were no uncommitted changes from other contributors because the clone was fresh.

### Files found

| File | Lines | What it contains |
|---|---|---|
| `data/golden.jsonl` | 30 | 30 tickets, ids t01–t30, 6 per label |
| `src/classifier.py` | 91 | Labels, the prompt, keyword mock, Ollama `/api/chat` call with a JSON-schema `format`, temperature 0, seed 42 |
| `src/run_eval.py` | 117 | Loads the dataset, scores it, applies the two gates, writes `results/<mode>.json`, has `--update-baseline` |
| `baseline.json` | 3 | `{"mock": 0.967}` |
| `tests/test_harness.py` | 100 | 7 unit tests |
| `.github/workflows/eval.yml` | 58 | `eval-mock` job (tests + mock eval on every PR and every push to main); `eval-ollama` job only through manual dispatch |
| `requirements.txt` | 1 | `pytest>=8.0` |
| `README.md` | 95 | Project description and claims |

### README claims checked by running them

| Claim | Command | What actually happened | Verified? |
|---|---|---|---|
| 7 unit tests pass | `python -m pytest -q` | `7 passed in 0.56s` | Yes |
| Mock gives 29/30 = 0.967, PASS | `python src/run_eval.py --mode mock` | `Accuracy: 29/30 = 0.967`, `RESULT: PASS`, exit 0 | Yes |
| t29 is wrongly classified as shipping because "partnership" contains "ship" | same | `t29: expected=other got=shipping` | Yes |
| Deleting the billing rule gives 23/30 = 0.767, billing recall 0, both gates fail, exit 1 | Run on a temporary copy with the billing line removed | `23/30 = 0.767`, billing `0.0`, both gate messages, exit 1 | Yes |
| The dataset has 30 tickets, 6 per label, unique ids, valid labels | Checked by hand and by `test_dataset_is_valid` | True | Yes |
| The real LLM path works | No local Ollama at audit time | Could not be verified yet. No real-model result was in the repository. | **No (not yet)** |

### Feature status at audit time

| Area | Status | Notes |
|---|---|---|
| Mock classifier | Complete | Deterministic. The t29 substring bug is known and deliberate. |
| Ollama client | Mostly complete | Uses structured JSON output, temperature 0, seed 42, `OLLAMA_MODEL`, and `OLLAMA_HOST`. Missing: catching socket timeouts (a `TimeoutError` would crash the run), latency measurement, a check that Ollama is up and the model is pulled, and a way to tell an infrastructure failure from a wrong answer. |
| Scoring | Partial | Has accuracy and per-label recall. No confusion matrix, latency, runtime, or invalid-response count. |
| Gates | Bug | Both rules (≥ 0.80, ≤ 0.05 drop) exist, but they compare the **rounded** accuracy (`round(x, 3)`), and there is no float tolerance at exact thresholds. |
| Baselines | Partial | A single flat `{mode: accuracy}` map. No separation by model or dataset and no metadata. `--update-baseline` would also silently lower a baseline. |
| Real-model results | Missing | No measured Llama numbers anywhere. |
| Prompt experiments | Missing | — |
| Second model | Missing | — |
| Expanded dataset | Missing | — |
| CI | Partial | The mock check runs on every PR. The real-LLM eval runs only by hand. A PR can lower `baseline.json` and pass. There is no dataset validation step and no real-LLM check on PRs. |
| Dashboard | Missing | — |
| Docs | Partial | The README is accurate for the mock path. It has no measured LLM results. |

## 2. Final status (2026-12-04, tested locally by the user before commit)

| Area | Status | Evidence |
|---|---|---|
| Original behaviour | Preserved | Mock 29/30 PASS; broken mock 23/30 FAIL, exit 1; the 7 original tests pass unchanged |
| Real LLM client | Complete | Infra errors vs invalid responses vs wrong answers; preflight check; warm-up; retries; 4 live tests pass |
| Metrics and gates | Complete, rounding bug fixed | Unrounded comparisons with a 1e-9 float tolerance; boundary tests |
| Baselines | Complete | Per mode/model/dataset with metadata; guarded updates; strictest of PR and base branch in CI |
| Experiments A–E, model comparison, expanded set | Complete | `EVALUATION_REPORT.md`, `experiments/results/` |
| Tests | 71 passed, 1 skipped (default); 4 passed (live) | `python -m pytest -q` |
| CI | Written and linted, simulated locally; **not yet run on GitHub** | `actionlint` clean |
| Dashboard | Complete | Starts and renders; checked visually and with Streamlit AppTest |
| Docs | Complete | README, EVALUATION_REPORT, DEMO_GUIDE, CHECKLIST, LABELING_POLICY |
| Commit and push | Done after the user tested locally | `git log origin/shaan-final-implementation` |

Bugs found and fixed while working: the gates compared rounded accuracy; a socket `TimeoutError` would crash a real run; `print_report` bound `sys.stdout` when the function was defined; first-ticket latency included model loading (fixed with an untimed warm-up); the dashboard listed duplicate runs; the `.gitignore` rule `results/` also hid the curated `experiments/results/` (now `/results/`).
