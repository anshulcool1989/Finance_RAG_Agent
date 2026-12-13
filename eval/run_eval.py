"""Evaluate the RAG pipeline on eval/questions.jsonl and log the run.

Per question it records retrieval hit / rank, whether the answer contains the key
facts, citation accuracy against the gold pages, and an LLM-judge verdict on
correctness and faithfulness (is every claim supported by the retrieved sources?).

Hallucination = an answerable question answered with claims the sources do not
support, OR an unanswerable question answered instead of refused.

    python -m eval.run_eval                       # full run with the configured models
    python -m eval.run_eval --retrieval-only      # no LLM needed: retrieval metrics only
    python -m eval.run_eval --retrieval-mode bm25 --top-k 8 --tag bm25-k8

Outputs: eval/runs/<run_id>.jsonl (per question) and one summary row appended to
eval/results.csv, which the app's "Evaluation log" page charts.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.chain import format_context, load_pipeline  # noqa: E402
from rag.config import Settings, get_settings  # noqa: E402

EVAL_DIR = ROOT / "eval"
RUNS_DIR = EVAL_DIR / "runs"
RESULTS_CSV = EVAL_DIR / "results.csv"

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You grade answers produced by a retrieval-augmented assistant over company annual reports.
Return ONLY a JSON object with these keys:
  "abstained": true if the answer declines to answer / says the information is not in the documents, else false.
  "correct": "yes", "partial" or "no" - does the answer match the REFERENCE answer's key facts (same figures, units, entity, period)? Ignore extra correct detail. If the reference says the information is not in the documents, "yes" only when the answer abstains.
  "faithful": true if EVERY factual claim in the answer is supported by the RETRIEVED SOURCES (not by your own knowledge); an abstention is faithful. false if any claim is absent from or contradicted by the sources.
  "unsupported_claims": list of the claims not supported by the sources (empty list if none).
  "reason": one short sentence.""",
        ),
        (
            "human",
            """QUESTION: {question}

REFERENCE ANSWER: {reference}

RETRIEVED SOURCES:
{context}

ANSWER TO GRADE:
{answer}""",
        ),
    ]
)


def norm(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return re.sub(r"\s+", " ", text)


def key_match(answer: str, groups: list[list[str]]) -> bool:
    a = norm(answer)
    return all(any(norm(v) in a for v in group) for group in groups)


def parse_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"judge returned no JSON: {text[:200]}")
    return json.loads(match.group(0))


def load_questions(path: Path, limit: int | None = None, ids: list[str] | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if ids:
        rows = [r for r in rows if r["id"] in ids]
    return rows[:limit] if limit else rows


def retrieval_metrics(q: dict, results) -> dict:
    gold = {(g["doc_id"], g["page"]) for g in q["gold_pages"]}
    got = [(r.meta["doc_id"], int(r.meta["page"])) for r in results]
    rank = next((i + 1 for i, key in enumerate(got) if key in gold), None)
    return {
        "retrieved": [f"{d}:p{p}" for d, p in got],
        "retrieval_hit": (rank is not None) if q["answerable"] else None,
        "retrieval_rr": (1.0 / rank if rank else 0.0) if q["answerable"] else None,
    }


def judge(judge_chain, q: dict, answer_text: str, context: str) -> dict:
    for attempt in range(3):
        try:
            raw = judge_chain.invoke(
                {"question": q["question"], "reference": q["reference_answer"], "context": context, "answer": answer_text}
            )
            verdict = parse_json(raw.content if hasattr(raw, "content") else str(raw))
            verdict["correct"] = str(verdict.get("correct", "no")).lower()
            verdict["faithful"] = bool(verdict.get("faithful", False))
            verdict["abstained"] = bool(verdict.get("abstained", False))
            return verdict
        except Exception as exc:  # noqa: BLE001 - keep the run going, record the failure
            err = str(exc)
            time.sleep(2 * (attempt + 1))
    return {"judge_error": err}


def evaluate_question(pipeline, judge_chain, q: dict, retrieval_only: bool) -> dict:
    flt = None  # questions are asked exactly as a user would: no manual company filter
    row = {"id": q["id"], "type": q["type"], "answerable": q["answerable"], "question": q["question"]}
    if retrieval_only:
        results, used_filter = pipeline.retrieve(q["question"], flt)
        row.update(retrieval_metrics(q, results), doc_filter=used_filter)
        return row

    ans = pipeline.ask(q["question"], flt)
    results_meta = [(c.doc_id, c.page) for c in ans.citations]
    gold = {(g["doc_id"], g["page"]) for g in q["gold_pages"]}
    rank = next((i + 1 for i, key in enumerate(results_meta) if key in gold), None)
    cited = [(c.doc_id, c.page) for c in ans.cited]
    row.update(
        answer=ans.text,
        doc_filter=ans.doc_filter,
        retrieved=[f"{d}:p{p}" for d, p in results_meta],
        cited=[f"{d}:p{p}" for d, p in cited],
        retrieval_hit=(rank is not None) if q["answerable"] else None,
        retrieval_rr=(1.0 / rank if rank else 0.0) if q["answerable"] else None,
        latency_s=ans.latency_s,
        abstained_rule=ans.not_found,
        uncited=ans.uncited,
    )
    if q["answerable"]:
        row["key_match"] = key_match(ans.text, q["must_include"]) if not ans.not_found else False
        if cited:
            row["citation_precision"] = sum(c in gold for c in cited) / len(cited)
            row["citation_doc_precision"] = sum(d in q["doc_ids"] for d, _ in cited) / len(cited)

    context = format_context(_as_results(ans))
    verdict = judge(judge_chain, q, ans.text, context) if judge_chain else {}
    row.update({f"judge_{k}": v for k, v in verdict.items()})
    abstained = ans.not_found or verdict.get("abstained", False)
    row["abstained"] = abstained
    if "judge_error" in verdict:
        row["hallucinated"] = None
    elif q["answerable"]:
        # A refusal on an answerable question is never correct, whatever the judge says.
        row["correct"] = 0.0 if abstained else {"yes": 1.0, "partial": 0.5}.get(verdict.get("correct"), 0.0)
        row["hallucinated"] = (not abstained) and not verdict.get("faithful", False)
    else:
        row["correct"] = 1.0 if abstained else 0.0
        row["hallucinated"] = not abstained
    return row


def _as_results(ans):
    """Rebuild the sources the model saw, for the judge."""
    from langchain_core.documents import Document

    from rag.retriever import Retrieved

    return [
        Retrieved(Document(page_content=c.snippet, metadata={"title": c.title, "page": c.page}), 0.0)
        for c in ans.citations
    ]


def _mean(values) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def summarize(rows: list[dict], retrieval_only: bool) -> dict:
    ans = [r for r in rows if r["answerable"]]
    neg = [r for r in rows if not r["answerable"]]
    s = {
        "n_questions": len(rows),
        "n_answerable": len(ans),
        "n_unanswerable": len(neg),
        "retrieval_hit_rate": _mean(r.get("retrieval_hit") for r in ans),
        "retrieval_mrr": _mean(r.get("retrieval_rr") for r in ans),
    }
    if retrieval_only:
        return s
    judged = [r for r in rows if r.get("hallucinated") is not None]
    s.update(
        hallucination_rate=_mean(r["hallucinated"] for r in judged),
        hallucination_rate_answerable=_mean(r["hallucinated"] for r in judged if r["answerable"]),
        hallucination_rate_unanswerable=_mean(r["hallucinated"] for r in judged if not r["answerable"]),
        accuracy=_mean(r.get("correct") for r in judged),
        accuracy_answerable=_mean(r.get("correct") for r in judged if r["answerable"]),
        key_fact_match=_mean(r.get("key_match") for r in ans),
        faithfulness=_mean(r.get("judge_faithful") for r in judged),
        citation_page_precision=_mean(r.get("citation_precision") for r in ans),
        citation_doc_precision=_mean(r.get("citation_doc_precision") for r in ans),
        correct_refusal_rate=_mean(r.get("abstained") for r in neg),
        false_refusal_rate=_mean(r.get("abstained") for r in ans),
        uncited_answer_rate=_mean(r.get("uncited") for r in rows if not r.get("abstained")),
        judge_errors=sum(1 for r in rows if "judge_judge_error" in r),
        avg_latency_s=_mean(r.get("latency_s") for r in rows),
    )
    return s


def append_csv(record: dict) -> None:
    fields = list(record.keys())
    if RESULTS_CSV.exists():
        with RESULTS_CSV.open(encoding="utf-8") as f:
            existing = csv.DictReader(f)
            old_fields = existing.fieldnames or []
            old_rows = list(existing)
        if set(fields) - set(old_fields):  # new metric columns: rewrite with the union
            merged = old_fields + [k for k in fields if k not in old_fields]
            with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=merged)
                w.writeheader()
                w.writerows(old_rows)
            fields = merged
        else:
            fields = old_fields
    else:
        with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writerow(record)


def run(settings: Settings, retrieval_only: bool, tag: str, limit=None, ids=None, judge_model=None, pace: float = 0, resume: str = "") -> dict:
    questions = load_questions(EVAL_DIR / "questions.jsonl", limit, ids)
    llm = None
    if retrieval_only:
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        llm = FakeListChatModel(responses=["unused"])
    pipeline = load_pipeline(settings, llm=llm)
    judge_chain = None
    if not retrieval_only:
        from rag.providers import get_llm

        judge_chain = JUDGE_PROMPT | get_llm(settings, model=judge_model or settings.judge_model or None, max_tokens=500)

    stamp = datetime.now(timezone.utc)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if resume:
        run_id = resume
        path = RUNS_DIR / f"{run_id}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        done = {r["id"] for r in rows}
        questions = [q for q in questions if q["id"] not in done]
        print(f"Resuming {run_id}: {len(done)} done, {len(questions)} to go", flush=True)
    else:
        run_id = stamp.strftime("%Y%m%d-%H%M%S") + (f"-{tag}" if tag else "")
        path = RUNS_DIR / f"{run_id}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            try:
                row = evaluate_question(pipeline, judge_chain, q, retrieval_only)
            except Exception as exc:  # noqa: BLE001 - e.g. a provider quota; keep what is done
                print(f"\nStopped at {q['id']}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                print(f"{len(rows)} questions saved. Continue later with: python -m eval.run_eval --resume {run_id} "
                      "(and the same model options)", flush=True)
                raise SystemExit(2) from exc
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            flag = "" if retrieval_only else f" halluc={row.get('hallucinated')} correct={row.get('correct')}"
            print(f"[{len(rows)}] {q['id']}: hit={row.get('retrieval_hit')}{flag}", flush=True)
            if pace and not retrieval_only and i < len(questions):
                time.sleep(pace)  # stay under free-tier requests-per-minute limits

    summary = summarize(rows, retrieval_only)
    record = {
        "run_id": run_id,
        "timestamp_utc": stamp.isoformat(timespec="seconds"),  # completion time for resumed runs
        "mode": "retrieval_only" if retrieval_only else "full",
        **settings.describe(),
        "judge_model": "" if retrieval_only else (judge_model or settings.judge_model or settings.llm_model),
        **summary,
    }
    if retrieval_only:
        record["llm_provider"] = record["llm_model"] = ""
    append_csv(record)
    print(json.dumps(record, indent=2))
    return record


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--tag", default="", help="label for this run (e.g. hybrid-k6)")
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--judge-model")
    p.add_argument("--resume", default="", help="run_id of an interrupted run to continue")
    p.add_argument("--pace", type=float, default=0, help="seconds to wait between questions (free-tier rate limits)")
    p.add_argument("--llm-provider")
    p.add_argument("--llm-model")
    p.add_argument("--embedding-provider")
    p.add_argument("--embedding-model")
    p.add_argument("--retrieval-mode", choices=["hybrid", "dense", "bm25"])
    p.add_argument("--top-k", type=int)
    p.add_argument("--fetch-k", type=int)
    p.add_argument("--chunk-size", type=int)
    p.add_argument("--chunk-overlap", type=int)
    p.add_argument("--reranker", choices=["none", "cross-encoder"])
    p.add_argument("--no-auto-filter", action="store_true", help="disable company detection from the question")
    a = p.parse_args()
    settings = get_settings(
        llm_provider=a.llm_provider,
        llm_model=a.llm_model,
        embedding_provider=a.embedding_provider,
        embedding_model=a.embedding_model,
        retrieval_mode=a.retrieval_mode,
        top_k=a.top_k,
        fetch_k=a.fetch_k,
        chunk_size=a.chunk_size,
        chunk_overlap=a.chunk_overlap,
        reranker=a.reranker,
        auto_doc_filter=False if a.no_auto_filter else None,
    )
    run(settings, a.retrieval_only, a.tag, a.limit, a.ids, a.judge_model, a.pace, a.resume)


if __name__ == "__main__":
    main()
