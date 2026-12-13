"""Evaluation log: every eval run, its hallucination rate, and per-question detail."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results.csv"
RUNS = ROOT / "eval" / "runs"

st.set_page_config(page_title="Evaluation log", page_icon="📊", layout="wide")
st.title("Evaluation log")
st.caption(
    "47 questions with known answers and pages (39 answerable, 8 deliberately unanswerable). "
    "**Hallucination** = an answer with claims the retrieved pages do not support, or an answer to an "
    "unanswerable question instead of a refusal. Judged by an LLM against the retrieved sources."
)

if not RESULTS.exists():
    st.info("No runs yet. Run `python -m eval.run_eval` to create the first one.")
    st.stop()

df = pd.read_csv(RESULTS)
full = df[df["mode"] == "full"] if "mode" in df else df
latest = full.iloc[-1] if len(full) else None

if latest is not None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hallucination rate", f"{latest['hallucination_rate']:.0%}")
    c2.metric("Accuracy", f"{latest['accuracy']:.0%}")
    c3.metric("Citation page precision", f"{latest['citation_page_precision']:.0%}")
    c4.metric("Correct refusals", f"{latest['correct_refusal_rate']:.0%}")
    st.caption(f"Latest full run: {latest['run_id']} · {latest['llm_model']} · {latest['retrieval_mode']} · k={latest['top_k']}")

    st.subheader("Hallucination rate by run")
    st.bar_chart(full.set_index("run_id")["hallucination_rate"], y_label="hallucination rate", x_label="run")
else:
    st.info("Only retrieval-only runs so far (no LLM was configured). Their retrieval metrics are below.")

st.subheader("Retrieval hit rate by run")
st.caption("Share of answerable questions where a gold page was among the retrieved passages.")
st.bar_chart(df.set_index("run_id")["retrieval_hit_rate"], y_label="hit rate", x_label="run")

st.subheader("All runs")
st.dataframe(df.iloc[::-1], width="stretch", hide_index=True)

st.subheader("Per-question results")
run_id = st.selectbox("Run", df["run_id"].iloc[::-1])
path = RUNS / f"{run_id}.jsonl"
if path.exists():
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    detail = pd.DataFrame(rows)
    only_bad = st.toggle("Only hallucinations and misses")
    if only_bad:
        mask = pd.Series(False, index=detail.index)
        if "hallucinated" in detail:
            mask |= detail["hallucinated"].fillna(False).astype(bool)
        if "retrieval_hit" in detail:
            mask |= detail["retrieval_hit"].eq(False)
        detail = detail[mask]
    st.dataframe(detail, width="stretch", hide_index=True)
else:
    st.caption("Per-question file not found for this run.")
