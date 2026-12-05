# Project completion checklist

Status as of 2026-12-04. ✅ = done and verified by running it. ⏳ = needs an action that hasn't happened yet.

## Original requirements
- ✅ Classifier with five labels (`billing`, `technical`, `account`, `shipping`, `other`)
- ✅ Golden dataset: 30 tickets, 6 per label, unique ids, valid labels. Unchanged.
- ✅ Mock reproduces 29/30 = 0.967, PASS, with the t29 "partnership" miss
- ✅ Broken mock reproduces 23/30 = 0.767, billing recall 0, both gates FAIL, exit 1 (without editing code)
- ✅ The original 7 unit tests are preserved and pass
- ✅ Gates: minimum 0.80 and maximum drop 0.05, on unrounded values; exit 0 = PASS, 1 = FAIL
- ✅ Real Llama 3.2 3B through local Ollama: structured JSON, temperature 0, seed 42, `OLLAMA_MODEL`, `OLLAMA_HOST`

## Real LLM and harness
- ✅ Timeouts, connection errors, HTTP errors and malformed bodies are infrastructure errors (exit 2, never PASS, never mock fallback)
- ✅ Invalid JSON and unknown labels count as wrong answers
- ✅ Metrics: accuracy, correct/incorrect, per-label recall and precision, confusion matrix, latency (avg/median/p95/max), runtime, invalid count
- ✅ Separate baselines per mode, model and dataset, with metadata (model, prompt version and hash, dataset hash, time, commit)
- ✅ Baseline guard: refuses below-minimum, lower, experimental and errored runs
- ✅ CI compares against the base branch's baseline (strictest wins)

## Experiments (all in `experiments/results/`, see EVALUATION_REPORT.md)
- ✅ A mock, B broken mock
- ✅ C original prompt, D improved prompt (v2 and production v3)
- ✅ E degraded prompts: all three caught (exit 1)
- ✅ Model comparison: Llama 3.2 3B vs Qwen 2.5 3B
- ✅ Expanded dataset (100 tickets, dev/test split), both models on the held-out test split
- ✅ Determinism rerun: identical predictions

## Testing
- ✅ `python -m pytest -q`: 71 passed, 1 skipped (the live module, skipped by design)
- ✅ `RUN_OLLAMA_LIVE=1 python -m pytest -m live`: 4 passed
- ✅ `python src/validate_dataset.py`: both datasets OK
- ✅ The eval-mock CI steps run locally in a clean venv with only `requirements-ci.txt`
- ✅ Both workflows pass `actionlint`

## Dashboard and docs
- ✅ Streamlit dashboard starts (`streamlit run dashboard/app.py`); renders with no exceptions in mock and real modes
- ✅ README, EVALUATION_REPORT, DEMO_GUIDE, PROJECT_STATUS, LABELING_POLICY

## Still to do
- ✅ **The user tested everything locally** (tests, datasets, mock, broken mock, Llama, Qwen, dashboard), 2026-12-04
- ✅ Committed on `shaan-final-implementation` and pushed after the user approved
- ⏳ First GitHub Actions run on the pushed branch. **Not yet run, status unknown.**
- ⏳ Branch protection (`eval-mock` as a required check). Only the repository owner can enable it.
- ⏳ Human review of the AI-assisted expanded-dataset labels
