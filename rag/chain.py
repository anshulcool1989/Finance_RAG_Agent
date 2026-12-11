"""Answer generation with enforced page citations.

The model only sees numbered sources ([S1], [S2], ...). It must cite them per claim or say
the answer is not in the documents. Citations are then mapped back to (file, page)."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import Settings
from .documents import DocInfo, detect_docs, load_catalog
from .retriever import Retrieved, Retriever

NOT_FOUND = "Not found in the provided documents."

SYSTEM_PROMPT = f"""You are a careful financial-report analyst. Answer the user's question using ONLY the numbered sources below, which are excerpts from company annual reports and filings.

Rules:
1. Every sentence that states a fact or a number must end with the source tag(s) it came from, e.g. [S2] or [S1][S4]. Use only tags that appear below.
2. Copy figures exactly as written, with their currency, unit (million, crore, %) and period. Do not convert currencies or units. Do not compute new figures unless the question asks for a calculation, and then show the inputs with their tags.
3. Make clear which company and which fiscal year each figure belongs to.
4. If the sources do not contain the answer, reply with exactly: "{NOT_FOUND}" and nothing else. Never use outside knowledge, and never guess.
5. Be concise: a direct answer first, then at most a few supporting sentences."""

HUMAN_PROMPT = """Sources:
{context}

Question: {question}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)])
CITE_RE = re.compile(r"\[S(\d+)\]")


@dataclass
class Citation:
    tag: str
    doc_id: str
    title: str
    company: str
    file: str
    page: int
    url: str
    snippet: str
    cited: bool


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation]  # all retrieved sources, cited ones flagged
    not_found: bool
    uncited: bool  # answered but cited nothing: treat with suspicion
    doc_filter: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    contexts: list[str] = field(default_factory=list)

    @property
    def cited(self) -> list[Citation]:
        return [c for c in self.citations if c.cited]


def format_context(results: list[Retrieved]) -> str:
    blocks = []
    for i, r in enumerate(results, start=1):
        m = r.meta
        blocks.append(f"[S{i}] {m['title']}, PDF page {m['page']}\n{r.doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def is_not_found(text: str) -> bool:
    t = text.strip().strip('"').lower()
    return t.startswith(NOT_FOUND.lower()[:30]) or (len(t) < 120 and "not found in the provided documents" in t)


def build_answer(question: str, raw: str, results: list[Retrieved], catalog: dict[str, DocInfo]) -> Answer:
    raw = raw.strip()
    used = {int(n) for n in CITE_RE.findall(raw)}
    valid = {n for n in used if 1 <= n <= len(results)}
    # Drop tags that point at no source rather than show a broken citation.
    text = CITE_RE.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", raw)
    citations = []
    for i, r in enumerate(results, start=1):
        m = r.meta
        doc = catalog[m["doc_id"]]
        citations.append(
            Citation(
                tag=f"S{i}",
                doc_id=m["doc_id"],
                title=m["title"],
                company=m["company"],
                file=m["file"],
                page=int(m["page"]),
                url=doc.page_url(int(m["page"])),
                snippet=r.doc.page_content,
                cited=i in valid,
            )
        )
    not_found = is_not_found(text)
    return Answer(
        question=question,
        text=NOT_FOUND if not_found else text,
        citations=citations,
        not_found=not_found,
        uncited=not not_found and not valid,
        contexts=[r.doc.page_content for r in results],
    )


class RAGPipeline:
    def __init__(self, settings: Settings, retriever: Retriever, llm):
        self.settings = settings
        self.retriever = retriever
        self.catalog = load_catalog(settings)
        self.chain = PROMPT | llm | StrOutputParser()

    def resolve_filter(self, question: str, doc_filter: list[str] | None) -> list[str]:
        if doc_filter:
            return list(doc_filter)
        if self.settings.auto_doc_filter:
            return detect_docs(question, self.catalog)
        return []

    def retrieve(self, question: str, doc_filter: list[str] | None = None) -> tuple[list[Retrieved], list[str]]:
        flt = self.resolve_filter(question, doc_filter)
        return self.retriever.retrieve(question, doc_filter=flt or None), flt

    def ask(self, question: str, doc_filter: list[str] | None = None) -> Answer:
        t0 = time.time()
        results, flt = self.retrieve(question, doc_filter)
        if not results:
            answer = Answer(question, NOT_FOUND, [], True, False, flt)
        else:
            raw = self.chain.invoke({"context": format_context(results), "question": question})
            answer = build_answer(question, raw, results, self.catalog)
            answer.doc_filter = flt
        answer.latency_s = round(time.time() - t0, 2)
        return answer


def load_pipeline(settings: Settings, llm=None) -> RAGPipeline:
    """Build everything the app and the evaluator need (index is built on first use)."""
    from .ingest import build_vector_index, load_chunks
    from .providers import get_llm

    chunks = load_chunks(settings)
    store = build_vector_index(settings, chunks) if settings.uses_embeddings else None
    retriever = Retriever(settings, chunks, store)
    return RAGPipeline(settings, retriever, llm or get_llm(settings))
