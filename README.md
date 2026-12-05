# Catching LLM Regressions Before They Ship

**An evaluation harness for an LLM ticket classifier, with CI regression testing.** EECS 4740 Artificial Intelligence, group project.

## Overview

**The LLM feature:** a customer-support ticket classifier. It reads one ticket and returns exactly one of five labels: `billing`, `technical`, `account`, `shipping`, `other`.

**The models:** Llama 3.2 3B (default) and Qwen 2.5 3B. Both are free open-weight models that run locally with [Ollama](https://ollama.com). There's no API key and no account, and the project costs **$0**. The reply is forced into JSON whose `label` must be one of the five labels (structured output). Temperature is 0 and the seed is fixed at 42.

**The harness:** runs the classifier on a labelled golden dataset, measures accuracy, per-label recall and precision, a confusion matrix, latency and invalid replies, and then applies two gates:

1. **Minimum quality:** accuracy ≥ **0.80**.
2. **No regression:** accuracy may not fall more than **0.05** below the accepted baseline.

PASS exits with code **0**, FAIL with **1**. An evaluation that could not run (Ollama down, model missing, invalid dataset) exits with **2** and is **never** reported as PASS.

**CI:** GitHub Actions runs the tests, the dataset checks and the mock regression gate on every PR and every push to `main`. It runs the real-LLM regression gate on PRs that touch the classifier, prompts, eval logic, data or baselines, and on demand.

## Problem statement

LLM features fail quietly. A reworded prompt, a model upgrade or a "harmless" refactor can make answers worse while every conventional unit test still passes. This harness treats LLM quality like any other tested property. It uses a fixed labelled dataset, a deterministic setup and an automatic pass/fail decision wired into CI, so a regression turns the pull-request check red before it is merged.

A classifier was chosen because every answer is simply right or wrong against a known label, so the metric is plain accuracy. No LLM judge or fuzzy similarity is needed.

## Architecture

```
 data/golden.jsonl ─┐                                   ┌─ baseline.json (accepted, per mode/model/dataset)
 data/expanded.jsonl┤                                   │  + base-branch baseline in CI (strictest wins)
                    ▼                                   ▼
            dataset.py ──► run_eval.py ──► classifier.py ──► score() ──► gates ──► PASS / FAIL / ERROR
          (load, split,     (runner, CLI)   mock rules  |                         exit 0 / 1 / 2
           validate, hash)                  Ollama /api/chat ◄── prompts.py (versioned)
                                   │
                                   └──► results/<run>.json, results/history.jsonl ──► dashboard/app.py
```

| Part | File | What it does |
|---|---|---|
| Original dataset | `data/golden.jsonl` | 30 tickets, 6 per label (unchanged from the original project) |
| Expanded dataset | `data/expanded.jsonl` | 100 tickets, 20 per label, a 40 dev / 60 test split, tags (AI-assisted, see below) |
| Labelling policy | `data/LABELING_POLICY.md` | How ambiguous tickets are labelled |
| Prompts | `src/prompts.py` | Versioned prompts: `v1` original, `v3` production, candidates and experimental degradations |
| Feature | `src/classifier.py` | Keyword mock, Ollama client (structured output, timeouts, error classes), preflight check |
| Datasets | `src/dataset.py` | Loading, splits, validation, content hash |
| Harness | `src/run_eval.py` | Runner, metrics, gates, baselines, result files, CLI |
| Validation CLI | `src/validate_dataset.py` | Dataset checks used by CI |
| Comparison | `src/compare_models.py` | Side-by-side tables of models or prompts |
| Dashboard | `dashboard/app.py` | Streamlit demo UI (dark theme) |
| Experiments | `experiments/run_all.sh`, `experiments/results/` | Every measured experiment, re-runnable |
| Tests | `tests/` | 7 original tests (`test_harness.py`) plus extended unit tests and live Ollama tests |
| CI | `.github/workflows/eval.yml`, `llm-eval.yml` | `eval-mock` check and the real-LLM check |

### Two modes
- **`mock`:** a keyword rule set stands in for the model. It is instant and deterministic, so CI runs it on every PR. **It is not an LLM.** It tests the harness and the pipeline. Its one miss is real and instructive: t29 ("partner**ship** program") is labelled `shipping`.
- **`ollama`:** the real feature. Each ticket is one `/api/chat` call. Outcomes are kept apart:
  - `ok`: a valid label (which may still be wrong).
  - `invalid_response`: not JSON, or a label outside the five. It **counts as a wrong answer**.
  - `infra_error`: timeout, connection refused or HTTP error. This is **not** a model mistake. It is retried once (`--retries`), and if it persists the run is `ERROR` (exit 2). A failed real run is **never** replaced with mock predictions.

## Install

### macOS (Apple Silicon or Intel)

```zsh
# 1. Tools (Homebrew: https://brew.sh)
brew install python@3.12 git ollama

# 2. Get the code
git clone https://github.com/Shivom2110/eval-harness.git
cd eval-harness
git checkout shaan-final-implementation      # once the branch is published

# 3. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 4. Local LLMs (about 2 GB each)
ollama serve > /dev/null 2>&1 &              # or: brew services start ollama
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
```

### Linux

```bash
sudo apt install python3 python3-venv git      # or your distro's equivalent
curl -fsSL https://ollama.com/install.sh | sh  # official installer
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
ollama pull llama3.2:3b && ollama pull qwen2.5:3b
```

### Windows

Install Python 3.12 from python.org and Ollama from https://ollama.com/download. Then run these in PowerShell:

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt
ollama pull llama3.2:3b; ollama pull qwen2.5:3b
```

Only the mock mode, the tests and the dashboard need Python. The real mode also needs Ollama. `OLLAMA_HOST` (default `http://localhost:11434`) and `OLLAMA_MODEL` (default `llama3.2:3b`) change the defaults.

## Usage

All commands run from the repository root with the virtual environment active.

```zsh
# Unit tests (no model needed)
python -m pytest -q
RUN_OLLAMA_LIVE=1 python -m pytest -m live -v           # real Ollama integration tests

# Dataset validation
python src/validate_dataset.py

# Mock evaluation (offline)
python src/run_eval.py --mode mock                       # PASS, exit 0
python src/run_eval.py --mode mock --mock-variant broken-billing   # controlled regression: FAIL, exit 1

# Real LLM evaluation
python src/run_eval.py --mode ollama                     # llama3.2:3b, production prompt v3, golden set
python src/run_eval.py --mode ollama --model qwen2.5:3b
python src/run_eval.py --mode ollama --prompt v1         # original prompt
python src/run_eval.py --mode ollama --prompt degraded-swapped     # deliberately broken prompt
python src/run_eval.py --mode ollama --dataset expanded --split test

# Model comparison
python src/compare_models.py --models llama3.2:3b qwen2.5:3b --dataset golden
python src/compare_models.py --from-results experiments/results    # table of all saved experiments

# Re-run every experiment in the report (about 20 minutes)
bash experiments/run_all.sh

# Dashboard
streamlit run dashboard/app.py                           # http://localhost:8501
```

Useful flags: `--output FILE` (save the report), `--timeout`, `--retries`, `--baseline-file` (repeatable, strictest wins), `--experiment NAME`, `--quiet`, `--no-warmup`. Every run writes `results/<run_id>.json` and `results/<mode>.json` (latest), and appends one line to `results/history.jsonl`.

## Baselines

`baseline.json` holds one record per **mode + model + dataset**, for example `mock/golden`, `ollama/llama3.2:3b/golden` or `ollama/qwen2.5:3b/expanded-test`. Each record stores the unrounded accuracy, correct/total, the model, the prompt version and its hash, the dataset's content hash, the time and the git commit. The original top-level `"mock": 0.967` field is kept so old tooling still works.

- Baselines are **not** per prompt. A prompt change is exactly what the gate must judge against the accepted baseline.
- Models are never gated against each other's baselines.
- If the dataset's content hash differs from the baseline's, the gate fails. The comparison would not be valid.

### Baseline update policy

1. Only run `--update-baseline` deliberately, in a PR that explains why. The diff to `baseline.json` is then visible in review.
2. The harness **refuses** to record a baseline that is below 0.80, comes from an `ERROR` run, comes from an experimental run (broken mock or degraded prompt), or is **lower** than the current one. Lowering needs `--allow-lower-baseline` and a justification in review.
3. In CI the gate checks both the PR's `baseline.json` and the **base branch's** accepted `baseline.json`, and uses the stricter one. Lowering the number in a PR therefore cannot make a regression pass.

## CI on GitHub Actions

| Workflow | Job (check name) | When | What |
|---|---|---|---|
| `eval.yml` | **`eval-mock`** | every PR, every push to `main`, manual | validate datasets, unit tests, mock regression gate against the PR and base baselines, gate self-test (the broken mock must exit 1), upload `results/` |
| `llm-eval.yml` | **`eval-ollama`** | PRs touching `src/classifier.py`, `src/prompts.py`, `src/run_eval.py`, `src/dataset.py`, `data/**`, `baseline.json`, `requirements*.txt`; manual (choose model, dataset, split) | install Ollama, start it and wait until ready, pull the model (cached), run the real eval against the PR and base baselines, upload results and the Ollama log; 45-minute timeout |

Both workflows have `permissions: contents: read`, use no secrets, and upload artifacts even when the gate fails.

**Branch protection (repository owner only):** go to *Settings → Branches → Add branch protection rule* for `main`. Tick *Require status checks to pass before merging*, then add `eval-mock` (and `eval-ollama` if you want every PR to wait for the real model). The `eval-ollama` check only runs on PRs that touch the listed paths, so making it required blocks PRs that don't trigger it. Keep it optional, or use a ruleset with path conditions. This branch does **not** enable branch protection. Only the owner can.

## Measured results

Measured locally on an M2 MacBook Air. The full details, per-ticket analysis and reproduction steps are in **[EVALUATION_REPORT.md](EVALUATION_REPORT.md)**, and the raw files are in `experiments/results/`. No real-model run had an invalid response or an infrastructure error.

### Golden set (original 30 tickets)

| Classifier | Prompt | Accuracy | Gates |
|---|---|---|---|
| Mock keyword rules | – | 29/30 = **0.967** | PASS (exit 0) |
| Llama 3.2 3B | v1 (original) | 27/30 = **0.900** | PASS |
| Llama 3.2 3B | v3 (production) | 26/30 = **0.867** | PASS (accepted baseline) |
| Qwen 2.5 3B | v1 (original) | 29/30 = **0.967** | PASS |
| Qwen 2.5 3B | v3 (production) | 28/30 = **0.933** | PASS (accepted baseline) |

### Expanded set, held-out test split (60 tickets)

| Classifier | Prompt | Accuracy | Shipping recall | Avg latency |
|---|---|---|---|---|
| Mock keyword rules | – | 38/60 = **0.633** (FAIL) | 0.75 | <1 ms |
| Llama 3.2 3B | v3 | 55/60 = **0.917** | 1.00 | 996 ms |
| Qwen 2.5 3B | v3 | 51/60 = **0.850** | 0.42 | 763 ms |

### Regression detection

| Change | Accuracy (baseline) | Result | Exit |
|---|---|---|---|
| Mock: billing rule disabled | 23/30 = 0.767 (0.967), billing recall 0 | **FAIL**, both gates | 1 |
| Llama: prompt without category list | 17/30 = 0.567 (0.867) | **FAIL**, both gates | 1 |
| Llama: definitions swapped between labels | 7/30 = 0.233 (0.867) | **FAIL**, both gates | 1 |
| Qwen: prompt without category list | 21/30 = 0.700 (0.933) | **FAIL**, both gates | 1 |
| Llama: production prompt, run again | 26/30 = 0.867 (0.867), identical predictions | PASS | 0 |

### Key findings

- **The gates catch real regressions.** Every deliberately broken change failed with exit 1, and the unchanged rerun passed with byte-identical predictions.
- **The prompt chosen on the dev split did not generalise.** v3 beat v1 on the 40 dev tickets (76 against 74 of 80 across both models). On golden and held-out test it was equal or 1 ticket worse. We kept v3 rather than tune on the test set. See the report.
- **Llama 3.2 3B is the better default.** It leads on the larger, harder held-out set (55 against 51 of 60). Qwen 2.5 3B leads on the small golden set (28 against 26 of 30) and is about 20 % faster. Its shipping recall is fragile (0.42 on test).
- **The keyword mock is only a pipeline stand-in.** It scores 0.633 on realistic wording.

## Known limitations

- 30 and 60 tickets are small samples. One ticket is 3.3 or 1.7 pp, so 1–2 ticket differences are noise.
- The 100-ticket expanded set is **AI-assisted** and has not had independent human label review (see `data/LABELING_POLICY.md`).
- Each configuration was run once. Runs repeat exactly on the same machine, but GitHub's CPU runners may differ slightly from Apple Silicon. The 0.05 tolerance absorbs one golden ticket.
- Local 3B models are less accurate than large hosted models. The goal is to measure and gate, not to maximise accuracy.
- Invalid replies count as wrong answers and are not retried. Only infrastructure errors are retried.
- GitHub Actions results for this branch are only known after it is pushed. Branch protection must be enabled by the repository owner.

## Future improvements

- Human double-labelling of the expanded set, and a larger held-out set to settle v1 against v3.
- Several seeds per configuration, with confidence intervals (e.g. bootstrap) in the gate.
- Per-label minimum-recall gates, so one label can't collapse while overall accuracy stays above 0.80.
- Pin the Ollama version and model digests in CI, and record CI-specific baselines.
- Track cost and latency regressions, not just accuracy.
