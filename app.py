"""Streamlit chat app: ask questions about five annual reports, get answers that cite PDF pages."""
from __future__ import annotations

import os
import re

import streamlit as st

st.set_page_config(page_title="Finance Report Q&A", page_icon="📑", layout="wide")

# Deployed secrets (Streamlit Cloud "Secrets", HF Spaces "Variables and secrets") -> environment.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))
except Exception:  # noqa: BLE001 - no secrets file locally is fine
    pass

from rag.chain import NOT_FOUND, Answer, load_pipeline  # noqa: E402
from rag.config import get_settings  # noqa: E402
from rag.documents import load_catalog, render_page_png  # noqa: E402
from rag.providers import MissingCredentials  # noqa: E402

settings = get_settings()
catalog = load_catalog(settings)

EXAMPLES = [
    "What were Apple's total net sales for fiscal year 2026?",
    "How large was Berkshire Hathaway's insurance float at the end of 2025?",
    "What final dividend per share did the Infosys Board recommend for fiscal 2026?",
    "What was Bank of Maharashtra's gross NPA ratio as of 31 March 2026?",
    "Which audit firms signed Reliance's consolidated auditor's report?",
]


@st.cache_resource(show_spinner="Loading models and the document index (the first run builds it: a few minutes)...")
def get_pipeline():
    return load_pipeline(settings)


@st.cache_data(show_spinner=False, max_entries=64)
def page_image(file: str, page: int) -> bytes:
    return render_page_png(settings.pdf_dir / file, page)


def linkify(answer: Answer) -> str:
    """Turn [S1] tags into links that open the official PDF at the cited page."""
    by_tag = {c.tag: c for c in answer.citations}

    def repl(m: re.Match) -> str:
        c = by_tag.get(m.group(1))
        return f"[[{c.company}, p. {c.page}]]({c.url})" if c else ""

    return re.sub(r"\[(S\d+)\]", repl, answer.text)


def render_answer(answer: Answer, key: str) -> None:
    if answer.not_found:
        st.info(NOT_FOUND + " Try naming the company and fiscal year, or pick a document in the sidebar.")
    else:
        st.markdown(linkify(answer))
        if answer.uncited:
            st.warning("This answer cites no source, so it may not be grounded in the documents. Verify before use.")
    cited, others = answer.cited, [c for c in answer.citations if not c.cited]
    if cited:
        st.markdown("**Sources**")
        for c in cited:
            with st.expander(f"{c.tag} · {c.title} · PDF page {c.page}"):
                st.markdown(f"[Open the official PDF at page {c.page}]({c.url})")
                st.text(c.snippet[:1500])
                if st.toggle("Show the page", key=f"{key}-{c.tag}"):
                    st.image(page_image(c.file, c.page), width="stretch")
    if others:
        with st.expander(f"Also retrieved ({len(others)} passages not cited)"):
            for c in others:
                st.markdown(f"- {c.title}, [page {c.page}]({c.url})")
    meta = f"{answer.latency_s:.1f}s"
    if answer.doc_filter:
        meta += " · searched: " + ", ".join(catalog[d].company for d in answer.doc_filter)
    st.caption(meta)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("📑 Finance Report Q&A")
    st.caption("Answers come only from these filings, with the PDF page for every claim.")
    chosen = st.multiselect(
        "Limit to documents",
        options=list(catalog),
        format_func=lambda i: catalog[i].title,
        help="Leave empty to search everything. Company names in your question narrow the search automatically.",
    )
    st.markdown("**Documents**")
    for d in catalog.values():
        st.markdown(f"- [{d.title}]({d.source_url}) · {d.period}")
    with st.expander("Model settings"):
        st.json(settings.describe())
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("Ask the annual reports")
st.caption(
    "Apple 10-K FY2026 · Berkshire Hathaway AR 2025 · Infosys AR FY2025-26 · "
    "Reliance consolidated FY2025-26 · Bank of Maharashtra AR FY2025-26"
)

if settings.llm_provider == "none":
    st.error(
        "No language model is configured. Add `OPENAI_API_KEY`, `GEMINI_API_KEY` or `HF_TOKEN` to `.env` "
        "(or to the app's secrets when deployed) and restart. See the README."
    )
    st.stop()

try:
    pipeline = get_pipeline()
except MissingCredentials as exc:
    st.error(str(exc))
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

question = st.chat_input("Ask about revenue, profit, ratios, risks, management...") or st.session_state.pop("pending", None)

if not st.session_state.messages and not question:
    st.markdown("**Try one of these:**")
    cols = st.columns(len(EXAMPLES))
    for col, q in zip(cols, EXAMPLES):
        if col.button(q, width="stretch"):
            st.session_state.pending = q
            st.rerun()

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["answer"], key=f"m{i}")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the filings..."):
            try:
                answer = pipeline.ask(question, doc_filter=chosen or None)
            except Exception as exc:  # noqa: BLE001 - show provider errors in the UI
                st.error(f"The model call failed: {exc}")
                st.stop()
        render_answer(answer, key=f"m{len(st.session_state.messages)}")
    st.session_state.messages.append({"role": "assistant", "answer": answer})
