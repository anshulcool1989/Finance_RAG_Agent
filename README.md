# Finance RAG Assistant

Ask questions about five official annual reports and get answers that cite the exact PDF page
behind every claim. Built with **LangChain**, **Chroma**, **BM25 + vector hybrid retrieval**, and
**OpenAI**, **Google Gemini** or **open-source Hugging Face models**, served as a **Streamlit** web app with an
**evaluation log of hallucination rates**.

| Document | Company | Period | Pages |
|---|---|---|---|
| Form 10-K | Apple Inc. (US) | FY ended Sep 2026 | 123 |
| Annual Report | Berkshire Hathaway (US) | CY 2025 | 154 |
| Integrated Annual Report | Infosys (India, IT services) | FY 2025-26 | 383 |
| Consolidated financial statements | Reliance Industries (India) | FY 2025-26 | 105 |
| Annual Report | Bank of Maharashtra (India, bank) | FY 2025-26 | 233 |

The PDFs are in `data/pdfs/` (official sources are listed in `data/documents.json`).

## How it works

```
PDF ──► per-page text (pypdfium2) ──► ~1,800-char chunks, never crossing a page
                                        │   metadata: doc, company, PDF page
                                        ▼
                     ┌──────── BM25 (exact terms, figures) ────────┐
question ──► company │                                             ├─► reciprocal-rank ─► (optional cross-
            detection└──── Chroma vectors (bge-small / OpenAI) ────┘    fusion, top 8      encoder rerank)
                                                                              │
                     numbered sources [S1]..[S8] ──► LLM, told to answer ONLY from them,
                                                     tag every claim, or say "Not found"
                                                              │
                     [S#] tags ──► links to the official PDF at that page + snippet + page image
```

Design choices worth knowing:

- **One chunk = one page.** Chunks are split within a page, so every citation is a single, exact PDF page.
- **Hybrid retrieval.** Financial questions hinge on exact terms ("CASA", "float", "₹1,78,650 crore"); BM25 catches those, vectors catch paraphrases. Thousands separators are normalised, so Indian (1,78,650) and US (178,650) formats match.
- **Company routing.** If the question names a company, retrieval is restricted to its report, and a question naming several companies gets an equal share of passages from each (the sidebar also lets users pick documents by hand). On the eval set this lifted BM25 hit rate from 82% to 87%.
- **Guardrails.** Invalid citation tags are stripped; answers with no citation are flagged in the UI; "Not found in the provided documents." is the required refusal.
- **Page numbers are PDF pages**, which is what the links open. Printed page numbers differ (Indian exchange filings start with a cover letter).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # add OPENAI_API_KEY, GEMINI_API_KEY, or HF_TOKEN for open-source models
python -m rag.ingest          # chunks + vector index (a few minutes on CPU the first time)
streamlit run app.py
```

The app also builds the index on first launch if you skip `rag.ingest`.

### Choosing models (all via `.env`)

| Setup | Settings | Notes |
|---|---|---|
| OpenAI | `OPENAI_API_KEY=...` | `gpt-4.1-mini` by default; add `EMBEDDING_PROVIDER=openai` to skip local embeddings |
| Google Gemini | `GEMINI_API_KEY=...` | `gemini-3.5-flash` via Gemini's OpenAI-compatible API; add `EMBEDDING_PROVIDER=gemini` for `gemini-embedding-001` |
| Open source | `HF_TOKEN=...` | LLM via Hugging Face Inference Providers (`meta-llama/Llama-3.3-70B-Instruct` default); embeddings with local `BAAI/bge-small-en-v1.5` |
| Fully local | `LLM_PROVIDER=openai_compatible`, `LLM_BASE_URL=http://localhost:11434/v1` | Ollama / vLLM / LM Studio |
| No embeddings | `RETRIEVAL_MODE=bm25` | Lightest deploy; slightly weaker on paraphrased questions |

See `.env.example` for every option (top-k, chunk size, reranker, judge model).

## Evaluation

`eval/questions.jsonl` holds **47 questions** written from the reports, each with a reference answer,
the key facts that must appear, and the gold PDF pages:

- 36 single-document questions (figures, ratios, people, dates) across all five reports
- 3 cross-document questions (e.g. Apple vs Berkshire net income)
- 8 **unanswerable** questions (future years, companies not in the corpus, false premises) that must be refused

```bash
python -m eval.run_eval                         # full run: answers + LLM judge
python -m eval.run_eval --retrieval-only        # no LLM needed
python -m eval.run_eval --retrieval-mode dense --top-k 6 --tag dense-k6   # compare configurations
python -m eval.run_eval --judge-model gpt-4.1   # stronger judge than the answering model
```

Each run writes per-question rows to `eval/runs/<run_id>.jsonl` and appends one summary row to
`eval/results.csv`. The app's **Evaluation log** page charts them.

| Metric | Meaning |
|---|---|
| `hallucination_rate` | Share of questions where the answer makes a claim the retrieved pages don't support (LLM judge), **or** answers an unanswerable question instead of refusing. Also split into `_answerable` / `_unanswerable`. |
| `accuracy` | Judge agreement with the reference answer (partial = 0.5); refusals count as correct for unanswerable questions |
| `key_fact_match` | Deterministic check: the answer contains the expected figures |
| `citation_page_precision` | Share of cited sources that are gold pages |
| `retrieval_hit_rate` / `retrieval_mrr` | Was a gold page retrieved, and how high |
| `correct_refusal_rate` / `false_refusal_rate` | Refusals on unanswerable / answerable questions |
| `uncited_answer_rate` | Answers that cite nothing |

### Results so far

**Full run** (`eval/results.csv`, run `20261213-151057-gemini35lite-bm25-k8`): answers by
`gemini-3.5-flash-lite`, judged by `gemini-3.1-flash-lite`, BM25 retrieval, top-8, all 47 questions.

| Metric | Value |
|---|---|
| **Hallucination rate** | **0%** (0 of 47: no unsupported claims, all 8 unanswerable questions refused) |
| Accuracy (judge vs reference) | 94% overall, 92% on answerable questions |
| Key figures present in the answer | 87% |
| Citation page precision | 80% (cited pages that are gold pages; most others are pages that repeat the same figure) |
| Correct refusals / false refusals | 100% / 5% (2 answerable questions refused) |
| Answers with no citation | 3% (1 answer) |

Misses worth knowing: Infosys free cash flow in US$ (the retrieved pages give it in ₹), one
cross-company question (Apple vs Berkshire headcount) refused, and the Infosys CEO's name missed in a
two-company question. A run with `gemini-3.5-flash` reached 19 of 47 questions (all correct, no
hallucinations) before the free tier's 20 requests/day limit; continue it with
`python -m eval.run_eval --resume 20261213-143956-gemini35-bm25-k8 --retrieval-mode bm25 --judge-model gemini-3.1-flash-lite`.

Caveat: the judge is a small model; re-judging with a stronger one (`--judge-model`) gives a stricter estimate.

**Retrieval tuning** with BM25 (no LLM needed):

| Run | top-k | chunk | company routing | hit rate | MRR |
|---|---|---|---|---|---|
| bm25-k6-nofilter | 6 | 1800 | off | 0.82 | 0.63 |
| bm25-k4 | 4 | 1800 | on | 0.77 | 0.65 |
| bm25-k6 | 6 | 1800 | on | 0.87 | 0.67 |
| bm25-k8 | 8 | 1800 | on | 0.90 | 0.68 |
| **bm25-k8-balanced (default)** | 8 | 1800 | on, per-company slots | 0.90 | 0.69 |
| bm25-k10 | 10 | 1800 | on | 0.97 | 0.69 |
| bm25-c1000-k6 | 6 | 1000 | on | 0.82 | 0.66 |
| bm25-c2600-k6 | 6 | 2600 | on | 0.90 | 0.69 |

Dense and hybrid runs need the embedding model (local bge-small, or Gemini/OpenAI embeddings); the
Gemini free tier allows 30k embedding tokens a minute, so indexing the ~900k-token corpus takes about 30 minutes there.

## Deploy

### Streamlit Community Cloud (free)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
2. Repository: this repo, branch `main`, main file `app.py`. Under **Advanced settings** pick Python 3.12.
3. In **Secrets**, paste your key (see `.streamlit/secrets.toml.example`):
   `OPENAI_API_KEY = "sk-..."`, `GEMINI_API_KEY = "..."` or `HF_TOKEN = "hf_..."`.
4. Deploy. The first start installs CPU PyTorch and builds the index (a few minutes); later starts reuse it until the app restarts.

Tip: with an OpenAI or Gemini key, also add `EMBEDDING_PROVIDER = "openai"` (or `"gemini"`) to the secrets for a faster first start.

### Hugging Face Spaces (Docker)

Create a Space with the **Docker** SDK, push this repo to it, and add `HF_TOKEN` (or `OPENAI_API_KEY`)
under *Settings → Variables and secrets*. The `Dockerfile` builds the index into the image.

## Project layout

```
app.py                      Streamlit chat UI
pages/1_Evaluation_log.py   Eval dashboard (runs, hallucination rate, per-question drill-down)
rag/config.py               Settings from env / secrets
rag/documents.py            Document catalog, PDF text and page rendering
rag/ingest.py               Page-level chunking, Chroma index
rag/retriever.py            BM25 + dense hybrid retrieval, RRF, optional rerank
rag/chain.py                Citation-enforcing prompt, answer + citation mapping
rag/providers.py            OpenAI / Hugging Face / OpenAI-compatible model factories
eval/questions.jsonl        47-question gold set
eval/run_eval.py            Evaluator and run logger
eval/results.csv            One row per evaluation run
scripts/fetch_pdfs.py       Re-download the PDFs from official sources
tests/                      pytest suite (runs offline)
```

## Known limitations

- Questions are answered one at a time; follow-ups should restate the company and year.
- Some Bank of Maharashtra pages are in Hindi with a legacy font, which extracts as unreadable text; the English pages carry the same figures.
- Bank of Maharashtra prints ₹ with a font that extracts as `<` (Reliance: `H`/`I`), so answers may show `< 7,019 crore`.
- Infographic pages (e.g. Infosys key trends) extract as jumbled text; the model can still cite them but numbers there are easier to misread.
- By default the judge is the answering model; use `--judge-model` with a stronger model for a stricter hallucination estimate.
