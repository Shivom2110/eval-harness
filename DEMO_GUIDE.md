# Five-minute classroom demo

**Goal:** show that the harness measures a real LLM, and that it automatically blocks a change that makes the LLM worse.

## Before class (about 10 minutes, once)

```bash
cd ~/eval-harness
source .venv/bin/activate          # created during setup; see README "Install"
ollama serve > /dev/null 2>&1 &    # skip if the Ollama app is already running
ollama list                        # must show llama3.2:3b and qwen2.5:3b
python -m pytest -q                # all tests should pass
streamlit run dashboard/app.py     # opens http://localhost:8501
```

Warm the model up once, so the first live run is not slow:
`python src/run_eval.py --mode ollama --quiet`.

Keep two windows open: the **dashboard** in a browser and a **terminal** in the repository folder.

## The demo

| Time | What to do | What to say |
|---|---|---|
| 0:00–0:45 | Dashboard header and sidebar | "LLM features break silently. A prompt edit can make the model worse and nobody notices. We built a harness that scores a ticket classifier on a labelled dataset and fails the build when quality drops. The classifier sorts tickets into 5 labels." |
| 0:45–1:45 | Sidebar: **Real LLM**, model `llama3.2:3b`, dataset `golden`, prompt `v3 · production`, then **Run evaluation** (about 30 s) | "This is Llama 3.2 3B running locally through Ollama. It's free and needs no API key. Temperature is 0, the seed is fixed, and the output is forced into JSON with only 5 allowed labels." Point to the accuracy, the baseline, the two green gates, the recall chart, and the confusion matrix. |
| 1:45–2:30 | Scroll to **Failed tickets** | "Every miss is listed with the expected and predicted label, so a regression can be traced to individual tickets." |
| 2:30–3:30 | **Regression demo** tab, then **Llama · definitions swapped** | "Here someone made a copy-paste mistake in the prompt. Watch the gates." Point to the red FAIL, the change in pp, and the CLI exit code 1. "In CI, exit code 1 turns the pull-request check red and blocks the merge." |
| 3:30–4:00 | Terminal: `python src/run_eval.py --mode mock --mock-variant broken-billing; echo "exit code: $?"` | "This is the same gate on the instant offline mock that runs on every pull request. Turning off one rule drops billing recall to 0, and the check fails with exit code 1." |
| 4:00–4:40 | **Experiments & model comparison** tab | "We compared Llama 3.2 3B with Qwen 2.5 3B using the same prompt, data and scoring." Read the numbers off the chart. "Each model has its own baseline, so they are never gated against each other." |
| 4:40–5:00 | Close | "The method is a labelled dataset, deterministic settings, two gates (minimum quality and maximum drop from the accepted baseline), and CI that compares against the base branch so a PR can't lower its own bar. Limitations: 30 to 100 tickets, AI-assisted labels on the expanded set, and a single run per configuration." |

## If something goes wrong

| Problem | Fix |
|---|---|
| Sidebar shows "Ollama unavailable" | Run `ollama serve` in a terminal and refresh the page. The mock demo and every saved result still work without Ollama. |
| "Model not pulled" | `ollama pull llama3.2:3b` |
| The first live run is slow | The model is loading into memory. Warm it up before class (see above). |
| No Wi-Fi in class | Everything runs locally. Saved results are in `experiments/results/`. |
| Port 8501 is busy | `streamlit run dashboard/app.py --server.port 8502` |

## Backup: terminal-only demo

```bash
python src/run_eval.py --mode mock                                   # PASS, exit 0
python src/run_eval.py --mode mock --mock-variant broken-billing     # FAIL, exit 1
python src/run_eval.py --mode ollama --prompt v3                     # real Llama, PASS
python src/run_eval.py --mode ollama --prompt degraded-swapped       # real Llama, FAIL
python src/compare_models.py --from-results experiments/results      # comparison table
```
