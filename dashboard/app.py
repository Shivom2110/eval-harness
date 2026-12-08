"""Streamlit dashboard for the LLM ticket-classifier evaluation harness.

Launch from the repository root:
    .venv/bin/streamlit run dashboard/app.py

Every number shown comes from a real evaluation: either one you run from the sidebar,
or a saved result file in experiments/results/ or results/. Nothing is hard-coded.
Runs started here never change baseline.json.
"""

import io
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from classifier import LABELS, MOCK_VARIANTS, check_ollama, resolve_host  # noqa: E402
from prompts import PRODUCTION_PROMPT_VERSION, PROMPTS  # noqa: E402
from run_eval import (  # noqa: E402
    BASELINE, MAX_DROP, MIN_ACCURACY, RESULTS_DIR, EvalConfig, run_evaluation, save_report,
)

EXPERIMENTS_DIR = ROOT / "experiments" / "results"

# ---- palette (dark mode of the validated reference palette) -----------------
SURFACE, PAGE, INK, INK2, GRID, AXIS = "#191919", "#0b0b0b", "#efefef", "#9c9c9c", "#303030", "#474747"
MODEL_COLORS = {"llama3.2:3b": "#338ced", "qwen2.5:3b": "#e76624", "mock": "#00a888"}
FALLBACK_COLORS = ["#d28e05", "#e24d8b", "#0aac23", "#9887ef"]
GOOD, CRITICAL, WARNING = "#0aac23", "#dc3c3d", "#fbb315"
SEQ_BLUE = ["#191919", "#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7"]
KIND_BADGE = {"mock": ("MOCK", "#00a888"), "real": ("REAL LLM", "#338ced"),
              "experimental": ("EXPERIMENTAL", "#d28e05")}

st.set_page_config(page_title="LLM Regression Harness", page_icon="🧪", layout="wide")

st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.6rem; max-width: 1400px; }}
  .tile {{ background:{SURFACE}; border:1px solid rgba(255,255,255,0.08); border-radius:10px;
           padding:14px 16px; height:100%; }}
  .tile .k {{ color:{INK2}; font-size:0.78rem; text-transform:uppercase; letter-spacing:.06em; }}
  .tile .v {{ color:{INK}; font-size:1.7rem; font-weight:650; margin-top:2px; }}
  .tile .s {{ color:{INK2}; font-size:0.8rem; margin-top:2px; }}
  .badge {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.75rem;
            font-weight:700; letter-spacing:.05em; color:#0b0b0b; margin-right:6px; }}
  .gate {{ background:{SURFACE}; border-radius:10px; padding:12px 16px; border-left:4px solid; }}
  .muted {{ color:{INK2}; }}
</style>
""", unsafe_allow_html=True)


def chart_theme():
    return {"config": {
        "background": SURFACE,
        "view": {"stroke": None},
        "axis": {"labelColor": INK2, "titleColor": INK2, "gridColor": GRID, "domainColor": AXIS,
                 "tickColor": AXIS, "labelFontSize": 12, "titleFontSize": 12, "titleFontWeight": 500},
        "legend": {"labelColor": INK2, "titleColor": INK2, "orient": "top"},
        "title": {"color": INK, "fontSize": 14, "anchor": "start", "fontWeight": 600},
        "text": {"color": INK},
    }}


@alt.theme.register("harness_dark", enable=True)
def _harness_dark():
    return alt.theme.ThemeConfig(chart_theme())


def model_color(name):
    if not name:
        return MODEL_COLORS["mock"]
    if name in MODEL_COLORS:
        return MODEL_COLORS[name]
    return FALLBACK_COLORS[hash(name) % len(FALLBACK_COLORS)]


# ---- data loading -----------------------------------------------------------

def load_saved_reports():
    reports, seen = {}, set()
    for folder, tag in ((EXPERIMENTS_DIR, "experiment"), (RESULTS_DIR, "local run")):
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.json")):
            if p.name in ("mock.json", "ollama.json"):
                continue  # "latest" copies of other files
            try:
                r = json.loads(p.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(r, dict) and r.get("run_id") and r.get("metrics") and r["run_id"] not in seen:
                seen.add(r["run_id"])
                label = f"[{tag}] {p.stem}" if tag == "experiment" else f"[{tag}] {r.get('experiment') or 'cli'} · {p.stem}"
                reports[label] = r
    return reports


@st.cache_data(ttl=10, show_spinner=False)
def ollama_status(host):
    return check_ollama(host, "llama3.2:3b", timeout=2)


@st.cache_data(ttl=10, show_spinner=False)
def ollama_models(host):
    try:
        import urllib.request
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2) as r:
            return sorted(m["name"] for m in json.loads(r.read()).get("models", []))
    except Exception:
        return []


def load_history():
    path = RESULTS_DIR / "history.jsonl"
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows)


# ---- rendering helpers ------------------------------------------------------

def tile(col, key, value, sub=""):
    col.markdown(f'<div class="tile"><div class="k">{key}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def gate_card(col, title, passed, detail):
    if passed is None:
        color, icon, word = INK2, "○", "NOT APPLIED"
    elif passed:
        color, icon, word = GOOD, "✔", "PASS"
    else:
        color, icon, word = CRITICAL, "✖", "FAIL"
    col.markdown(f'<div class="gate" style="border-left-color:{color}"><div class="muted" style="font-size:.78rem;'
                 f'text-transform:uppercase;letter-spacing:.06em">{title}</div><div style="font-size:1.15rem;'
                 f'font-weight:700;color:{color}">{icon} {word}</div><div class="muted" style="font-size:.85rem">'
                 f'{detail}</div></div>', unsafe_allow_html=True)


def pct(x):
    return "–" if x is None else f"{x * 100:.1f}%"


def render_report(report, key):
    kind_text, kind_color = KIND_BADGE.get(report.get("kind"), ("?", INK2))
    result = report["result"]
    res_color = {"PASS": GOOD, "FAIL": CRITICAL}.get(result, WARNING)
    res_icon = {"PASS": "✔", "FAIL": "✖"}.get(result, "⚠")
    who = report["model"] or f"keyword mock ({report.get('mock_variant')})"
    prompt = f" · prompt <b>{report['prompt_version']}</b> ({report.get('prompt_status')})" if report.get("prompt_version") else ""
    st.markdown(
        f'<span class="badge" style="background:{kind_color}">{kind_text}</span>'
        f'<span class="badge" style="background:{res_color}">{res_icon} {result}</span>'
        f' <b>{who}</b>{prompt} · dataset <b>{report["dataset"]["id"]}</b> ({report["dataset"]["size"]} tickets)'
        f' <span class="muted">· {report["timestamp"]} · run {report["run_id"]}'
        f'{" · " + report["experiment"] if report.get("experiment") else ""}</span>',
        unsafe_allow_html=True)
    if report.get("kind") == "experimental":
        st.info("Experimental run: a deliberately broken classifier or degraded prompt. It is shown to prove the "
                "gate catches regressions and is never used as a baseline.", icon="🧪")

    if result == "ERROR":
        for e in report.get("errors", []):
            st.error(e)
    m, g, lat = report.get("metrics"), report.get("gates"), report.get("latency")
    if not m:
        return

    reg = g["regression"]
    base = reg["baseline_accuracy"]
    c = st.columns(6)
    tile(c[0], "Accuracy", pct(m["accuracy"]), f"{m['correct']}/{m['total']} correct")
    tile(c[1], "Correct", m["correct"], f"of {m['total']} tickets")
    tile(c[2], "Incorrect", m["incorrect"], f"{m['invalid_responses']} invalid model replies")
    tile(c[3], "Accepted baseline", pct(base), (report["baseline"].get("record") or {}).get("source", "no baseline")
         .replace(str(ROOT) + "/", "") if base is not None else report["baseline"]["key"])
    delta = reg["delta_pp"]
    tile(c[4], "Change vs baseline", "–" if delta is None else f"{delta:+.1f} pp",
         f"allowed drop {MAX_DROP * 100:.0f} pp")
    tile(c[5], "Avg latency", "–" if not lat or lat["avg_ms"] is None else f"{lat['avg_ms']:.0f} ms",
         "" if not lat else f"total runtime {lat['total_runtime_s']:.1f} s")

    st.write("")
    c = st.columns(3)
    gate_card(c[0], "Minimum quality gate", g["min_quality"]["passed"],
              f"accuracy {pct(m['accuracy'])} must be ≥ {MIN_ACCURACY * 100:.0f}%")
    gate_card(c[1], "Regression gate", reg["passed"],
              "no accepted baseline for this model and dataset" if base is None else
              f"must be ≥ baseline − {MAX_DROP * 100:.0f} pp = {pct(reg['floor'])}")
    ident = g.get("dataset_identity", {})
    gate_card(c[2], "Dataset identity", ident.get("passed"),
              "same tickets as the baseline run" if ident.get("passed") else ident.get("reason", "dataset changed"))
    if g["failures"]:
        st.markdown("".join(f"<div style='color:{CRITICAL}'>✖ {f}</div>" for f in g["failures"]),
                    unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1, 1])
    with left:
        recall = pd.DataFrame([{"label": l, "recall": v, "n": sum(r["expected"] == l for r in report["rows"])}
                               for l, v in m["recall_per_label"].items() if v is not None])
        bars = alt.Chart(recall, title="Recall per category").mark_bar(
            color=model_color(report["model"]), cornerRadiusEnd=4, size=34).encode(
            x=alt.X("label:N", sort=LABELS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("recall:Q", scale=alt.Scale(domain=[0, 1]), title="recall", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("label:N", title="category"), alt.Tooltip("recall:Q", format=".1%"),
                     alt.Tooltip("n:Q", title="tickets")])
        labels = bars.mark_text(dy=-8, color=INK, fontSize=12).encode(text=alt.Text("recall:Q", format=".0%"))
        rule = alt.Chart(pd.DataFrame({"y": [MIN_ACCURACY]})).mark_rule(color=INK2, strokeDash=[4, 4]).encode(y="y:Q")
        st.altair_chart((bars + labels + rule).properties(height=300), width="stretch")
    with right:
        cm = m["confusion_matrix"]
        cells = pd.DataFrame([{"expected": e, "predicted": p, "count": cm["matrix"][e][p]}
                              for e in cm["rows"] for p in cm["columns"]])
        heat = alt.Chart(cells, title="Confusion matrix (rows: expected, columns: predicted)").mark_rect(
            stroke=SURFACE, strokeWidth=2, cornerRadius=3).encode(
            x=alt.X("predicted:N", sort=cm["columns"], title="predicted", axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("expected:N", sort=cm["rows"], title="expected"),
            color=alt.condition("datum.count == 0", alt.value("#242424"),
                                alt.Color("count:Q", scale=alt.Scale(range=SEQ_BLUE[1:], domainMin=1), legend=None)),
            tooltip=["expected:N", "predicted:N", "count:Q"])
        text = alt.Chart(cells).mark_text(fontSize=13, fontWeight=600).encode(
            x=alt.X("predicted:N", sort=cm["columns"]), y=alt.Y("expected:N", sort=cm["rows"]),
            text=alt.condition("datum.count > 0", "count:Q", alt.value("")),
            color=alt.condition("datum.count > 3", alt.value("#0b0b0b"), alt.value(INK)))
        st.altair_chart((heat + text).properties(height=300), width="stretch")

    misses = [r for r in report["rows"] if not r["correct"]]
    st.markdown(f"#### Failed tickets ({len(misses)})")
    if misses:
        st.dataframe(pd.DataFrame([{"id": r["id"], "expected": r["expected"], "predicted": r["predicted"],
                                    "status": r.get("status"), "text": r["text"],
                                    "latency_ms": round(r.get("latency_ms") or 0)} for r in misses]),
                     hide_index=True, width="stretch")
    else:
        st.success("Every ticket was classified correctly.", icon="✅")

    with st.expander("All tickets: expected vs predicted"):
        st.dataframe(pd.DataFrame([{"id": r["id"], "✓": "✔" if r["correct"] else "✖", "expected": r["expected"],
                                    "predicted": r["predicted"], "text": r["text"],
                                    "tags": ", ".join(r.get("tags", [])) if r.get("tags") else ""}
                                   for r in report["rows"]]), hide_index=True, width="stretch")

    rows_csv = io.StringIO()
    pd.DataFrame([{k: r.get(k) for k in ("id", "text", "expected", "predicted", "correct", "status", "latency_ms")}
                  for r in report["rows"]]).to_csv(rows_csv, index=False)
    d1, d2, _ = st.columns([1, 1, 4])
    d1.download_button("⬇ Full report (JSON)", json.dumps(report, indent=2), f"{report['run_id']}.json",
                       "application/json", key=f"dj-{key}")
    d2.download_button("⬇ Predictions (CSV)", rows_csv.getvalue(), f"{report['run_id']}.csv", "text/csv",
                       key=f"dc-{key}")


def run_with_progress(cfg):
    bar = st.progress(0.0, text="Starting…")
    cfg.progress = lambda i, n, row: bar.progress(i / n, text=f"{i}/{n} · {row['id']} → {row['predicted']}")
    report = run_evaluation(cfg)
    bar.empty()
    save_report(report, RESULTS_DIR)
    return report


# ---- page -------------------------------------------------------------------

st.markdown("## 🧪 Catching LLM Regressions Before They Ship")
st.markdown('<div class="muted">An evaluation harness for an LLM customer-support ticket classifier, with '
            'CI regression gates · EECS 4740 Artificial Intelligence</div>', unsafe_allow_html=True)

host = resolve_host()
ok, ollama_msg, _ = ollama_status(host)
available_models = ollama_models(host) if ok else []

with st.sidebar:
    st.markdown("### Run an evaluation")
    mode_label = st.radio("Mode", ["Mock (keyword rules)", "Real LLM (Ollama)"], horizontal=False)
    mode = "mock" if mode_label.startswith("Mock") else "ollama"
    datasets = {"golden (original 30)": ("golden", "all"), "expanded · test (60, held-out)": ("expanded", "test"),
                "expanded · dev (40)": ("expanded", "dev"), "expanded · all (100)": ("expanded", "all")}
    ds_label = st.selectbox("Dataset", list(datasets))
    if mode == "ollama":
        models = sorted(set(available_models) | {"llama3.2:3b", "qwen2.5:3b"})
        model = st.selectbox("Model", models, index=models.index("llama3.2:3b"))
        prompt_versions = list(PROMPTS)
        prompt = st.selectbox("Prompt version", prompt_versions, index=prompt_versions.index(PRODUCTION_PROMPT_VERSION),
                              format_func=lambda v: f"{v} · {PROMPTS[v]['status']}")
        st.caption(PROMPTS[prompt]["description"])
        variant = "normal"
        if ok:
            st.success(f"Ollama online · {host}", icon="🟢")
        else:
            st.error(f"Ollama unavailable. {ollama_msg}", icon="🔴")
    else:
        model, prompt = None, PRODUCTION_PROMPT_VERSION
        variant = st.selectbox("Mock variant", list(MOCK_VARIANTS),
                               format_func=lambda v: "normal (production rules)" if v == "normal"
                               else f"{v} · experimental")
    run_clicked = st.button("▶ Run evaluation", type="primary", width="stretch",
                            disabled=(mode == "ollama" and not ok))
    st.caption("Runs from the dashboard are saved to results/ and never change baseline.json.")
    st.markdown("---")
    st.markdown(f"**Gates**  \nminimum accuracy ≥ {MIN_ACCURACY:.0%}  \nmax drop vs baseline {MAX_DROP * 100:.0f} pp")

if run_clicked:
    name, split = datasets[ds_label]
    with st.spinner("Evaluating…"):
        st.session_state["report"] = run_with_progress(EvalConfig(
            mode=mode, model=model, dataset=name, split=split, prompt_version=prompt, mock_variant=variant,
            experiment="dashboard", baseline_files=[str(BASELINE)]))

tab_run, tab_compare, tab_demo, tab_hist = st.tabs(
    ["📊 Evaluation", "⚖️ Experiments & model comparison", "🚨 Regression demo", "🕒 History"])

saved = load_saved_reports()

with tab_run:
    options = (["Latest run from the sidebar"] if "report" in st.session_state else []) + list(saved)
    if not options:
        st.warning("No results yet. Run an evaluation from the sidebar, or run "
                   "`python src/run_eval.py --mode mock`.")
    else:
        default = 0
        for i, o in enumerate(options):
            if o.endswith("R_llama_golden_v3_rerun") and "report" not in st.session_state:
                default = i
        choice = st.selectbox("Showing", options, index=default)
        report = st.session_state["report"] if choice == "Latest run from the sidebar" else saved[choice]
        render_report(report, "main")

with tab_compare:
    exp = [r for k, r in saved.items() if k.startswith("[experiment]")]
    if not exp:
        st.warning("No saved experiment results. Run `bash experiments/run_all.sh`.")
    else:
        df = pd.DataFrame([{
            "experiment": r["experiment"], "kind": r["kind"], "model": r["model"] or "mock",
            "prompt": r.get("prompt_version") or "-", "dataset": r["dataset"]["id"],
            "accuracy": r["metrics"]["accuracy"], "correct": f"{r['metrics']['correct']}/{r['metrics']['total']}",
            "invalid": r["metrics"]["invalid_responses"],
            "avg_latency_ms": r["latency"]["avg_ms"], "runtime_s": r["latency"]["total_runtime_s"],
            "baseline": r["gates"]["regression"]["baseline_accuracy"], "result": r["result"],
            **{f"recall {l}": r["metrics"]["recall_per_label"].get(l) for l in LABELS}} for r in exp])
        df = df.sort_values("experiment")

        st.markdown("#### Model comparison · same prompt, same settings, same scoring")
        df["baseline"] = pd.to_numeric(df["baseline"])
        real = df[(df["kind"] == "real") & (df["model"] != "mock") & ~df["experiment"].str.startswith("R_")].copy()
        real["setup"] = real["dataset"] + " · " + real["prompt"]
        domain = [m for m in MODEL_COLORS if m in set(real["model"])]
        if not real.empty:
            color = alt.Color("model:N", scale=alt.Scale(domain=domain, range=[MODEL_COLORS[m] for m in domain]),
                              title=None)
            c1, c2 = st.columns(2)
            acc = alt.Chart(real, title="Accuracy by model, dataset and prompt").mark_bar(
                cornerRadiusEnd=4).encode(
                y=alt.Y("setup:N", title=None, sort=sorted(real["setup"].unique())),
                yOffset=alt.YOffset("model:N", sort=domain),
                x=alt.X("accuracy:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="accuracy"),
                color=color, tooltip=["model", "prompt", "dataset", "correct",
                                      alt.Tooltip("accuracy:Q", format=".1%")])
            rule = alt.Chart(pd.DataFrame({"x": [MIN_ACCURACY]})).mark_rule(color=INK2, strokeDash=[4, 4]).encode(x="x:Q")
            c1.altair_chart((acc + rule).properties(height=420), width="stretch")
            lat = alt.Chart(real, title="Average inference latency per ticket").mark_bar(
                cornerRadiusEnd=4).encode(
                y=alt.Y("setup:N", title=None, sort=sorted(real["setup"].unique())),
                yOffset=alt.YOffset("model:N", sort=domain),
                x=alt.X("avg_latency_ms:Q", title="milliseconds"), color=color,
                tooltip=["model", "prompt", "dataset", alt.Tooltip("avg_latency_ms:Q", format=".0f"),
                         alt.Tooltip("runtime_s:Q", format=".1f", title="total runtime (s)")])
            c2.altair_chart(lat.properties(height=420), width="stretch")
            st.caption("Dashed line: the 80% minimum quality gate. Each model is gated only against its own baseline.")

        st.markdown("#### All experiment results")
        st.dataframe(df.style.format(na_rep="–", formatter={"accuracy": "{:.1%}", "baseline": lambda v: "–" if pd.isna(v) else f"{v:.1%}",
                                      "avg_latency_ms": "{:.0f}", "runtime_s": "{:.1f}",
                                      **{f"recall {l}": lambda v: "–" if pd.isna(v) else f"{v:.0%}" for l in LABELS}}),
                     hide_index=True, width="stretch")
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        st.download_button("⬇ Experiment table (CSV)", buf.getvalue(), "experiments.csv", "text/csv")

with tab_demo:
    st.markdown("#### Prove the gate catches a regression")
    st.markdown("These runs switch on a controlled fault **without editing production code**: the broken mock uses "
                "a copy of the keyword rules with the billing rule removed, and the degraded prompts are separate "
                "experimental prompt versions. Results are labelled *experimental* and never become baselines.")
    c1, c2, c3 = st.columns(3)
    demo = None
    if c1.button("Broken mock · billing rule disabled", width="stretch"):
        demo = EvalConfig(mode="mock", mock_variant="broken-billing", experiment="dashboard-demo")
    if c2.button("Llama · prompt without definitions", width="stretch", disabled=not ok):
        demo = EvalConfig(mode="ollama", model="llama3.2:3b", prompt_version="degraded-no-definitions",
                          experiment="dashboard-demo")
    if c3.button("Llama · definitions swapped", width="stretch", disabled=not ok):
        demo = EvalConfig(mode="ollama", model="llama3.2:3b", prompt_version="degraded-swapped",
                          experiment="dashboard-demo")
    if not ok:
        st.caption(f"Real-model demos are disabled: {ollama_msg}")
    if demo:
        st.session_state["demo"] = run_with_progress(demo)
    if "demo" in st.session_state:
        d = st.session_state["demo"]
        code = {"PASS": 0, "FAIL": 1}.get(d["result"], 2)
        st.markdown(f"CLI equivalent exits with code **{code}**, which turns the CI check "
                    f"{'green' if code == 0 else 'red'}.")
        render_report(d, "demo")

with tab_hist:
    hist = load_history()
    if hist.empty:
        st.info("No local run history yet (results/history.jsonl is created by the first run).")
    else:
        hist = hist.sort_values("timestamp", ascending=False)
        st.dataframe(hist[["timestamp", "kind", "mode", "model", "prompt_version", "mock_variant", "dataset",
                           "accuracy", "correct", "total", "baseline_accuracy", "avg_latency_ms", "result"]]
                     .style.format({"accuracy": lambda v: "–" if pd.isna(v) else f"{v:.1%}",
                                    "baseline_accuracy": lambda v: "–" if pd.isna(v) else f"{v:.1%}",
                                    "avg_latency_ms": lambda v: "–" if pd.isna(v) else f"{v:.1f}"}),
                     hide_index=True, width="stretch")
        buf = io.StringIO()
        hist.to_csv(buf, index=False)
        st.download_button("⬇ History (CSV)", buf.getvalue(), "history.csv", "text/csv")
