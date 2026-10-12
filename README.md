# Eval harness for an LLM ticket classifier, with CI regression testing

## What this project is

**The LLM feature:** a customer support ticket classifier. It reads one ticket and returns one of five labels: `billing`, `technical`, `account`, `shipping`, `other`.

**The model:** Llama 3.2 (3B), a free open-source model from Meta, run locally with [Ollama](https://ollama.com). No API key, no account, no cost. Set `OLLAMA_MODEL` to try another model. The reply is forced into JSON with a fixed list of allowed labels (structured output), so it can always be scored.

**Total cost of the project: $0.** Python, pytest, Ollama, Llama 3.2 and GitHub Actions are all free. (GitHub Actions is free without limit on public repositories, and private repositories get 2,000 free minutes a month.)

**The eval harness:** runs the classifier on a hand-written golden dataset of 30 tickets with known correct labels, measures accuracy, and decides PASS or FAIL.

**CI:** GitHub Actions runs the harness on every pull request. If the score drops, the check goes red and (with branch protection) the change cannot be merged.

Why a classifier: every answer is simply right or wrong against a known label, so the metric is plain accuracy. A summarizer would need fuzzy scoring (an LLM judge or text similarity), which is harder to explain and to trust.

## How it works

```
data/golden.jsonl ──► classifier.classify() ──► predictions ──► score() ──► gates ──► PASS / FAIL (exit 0 / 1)
                        (mock or ollama)                                  ▲
                                                           baseline.json ─┘
```

| Part | File | What it does |
|---|---|---|
| Golden dataset | `data/golden.jsonl` | 30 tickets, 6 per label, each with an `expected` label |
| Feature | `src/classifier.py` | The prompt, the Ollama call, and an offline mock |
| Harness | `src/run_eval.py` | Runs the dataset, scores it, applies the gates, saves `results/<mode>.json` |
| Baseline | `baseline.json` | The last accepted accuracy, per mode |
| Unit tests | `tests/test_harness.py` | Checks the scoring, the gates, the response parsing, and the HTTP call (against a fake local Ollama server) |
| CI | `.github/workflows/eval.yml` | Runs the tests and the eval on GitHub Actions |

### Metrics
- **Accuracy** = correct / total. This is what the gates use.
- **Recall per label** = for each label, the share of its tickets that were labelled correctly. Reported to show *where* a regression happened.

### Pass/fail rules (both must hold)
1. **Minimum quality:** accuracy ≥ 0.80.
2. **No regression:** accuracy may not fall more than 0.05 below the baseline. With 30 tickets, one ticket is 0.033, so one flip is tolerated (LLM answers can vary between runs) and two or more fail.

### Two modes
- `mock`: a keyword rule set stands in for the model. It is instant and gives the same answer every time, so CI can run it on every pull request in seconds. **It is not an LLM**; it exists to test the harness and the pipeline.
- `ollama`: the real feature, a real LLM. Needs Ollama installed and running. Temperature is 0 with a fixed seed so runs repeat as closely as possible.

## Run it locally

```bash
pip install -r requirements.txt
python -m pytest -q                                   # 7 unit tests
python src/run_eval.py --mode mock          # the eval, offline
```

Expected mock output: `Accuracy: 29/30 = 0.967`, `RESULT: PASS`. The one miss is real and instructive: ticket t29 ("partnership program for resellers") is labelled `shipping` because the keyword "ship" appears inside "partner**ship**".

With the real LLM (install Ollama from https://ollama.com/download first; the model is about 2 GB):

```bash
ollama pull llama3.2
python src/run_eval.py --mode ollama --update-baseline   # first run: record the LLM baseline
python src/run_eval.py --mode ollama                      # later runs: compared against it
```

## See CI catch a regression

Delete the `billing` line from `MOCK_RULES` in `src/classifier.py` and run the mock eval. Verified output:

```
Accuracy: 23/30 = 0.767  (baseline: 0.967)
  billing    0.0
RESULT: FAIL
  - accuracy 0.767 is below the minimum 0.80
  - accuracy 0.767 dropped more than 0.05 below the baseline 0.967
```

The process exits with code 1, which turns the GitHub Actions check red. The same thing happens in `ollama` mode if a prompt edit makes the model worse.

## CI on GitHub Actions

- **Every pull request and push to `main`:** unit tests + mock eval. Free.
- **Manually** (Actions tab, "Run workflow", tick "live"): also installs Ollama on the GitHub runner, downloads Llama 3.2, and runs the real LLM eval. Still free, but it takes a few minutes, so it is not run on every pull request.
- To actually *block* merges, mark the `eval-mock` check as required in the repository's branch protection settings.
- Result files are uploaded as build artifacts so you can see which tickets failed.

## Changing the baseline on purpose

If a change is meant to improve the feature, run with `--update-baseline` and commit the new `baseline.json` in the same pull request. That makes every baseline change visible in review.

## Limitations (stated honestly)

- 30 tickets is small; one ticket moves accuracy by 3.3 points. It is enough to demonstrate the method, not to measure a production system.
- The labels were written by one person, and the tickets are short and clean.
- The mock score says nothing about the LLM's real accuracy. Only `--mode ollama` measures the LLM.
- A small 3B model running locally is less accurate than large paid models. That is fine here: the point is to measure it and catch regressions, not to have the best model.
- An unparseable reply or an unknown label is counted as a wrong answer, not retried.
