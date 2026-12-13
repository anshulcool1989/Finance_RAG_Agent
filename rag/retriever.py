"""Hybrid retrieval: BM25 (exact terms and figures) + dense vectors (meaning), fused with
reciprocal-rank fusion, optionally re-ranked by a cross-encoder."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .config import Settings

RRF_K = 60
_STOP = set(
    "a an and are as at be by for from has have in is it its of on or that the this to was were what which who will with "
    "how did does do during year".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case word/number tokens. Thousands separators are dropped so 1,78,650 == 178,650 == 178650."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text) if t not in _STOP]


@dataclass
class Retrieved:
    doc: Document
    score: float

    @property
    def meta(self) -> dict:
        return self.doc.metadata


class Retriever:
    def __init__(self, settings: Settings, chunks: list[Document], vector_store=None):
        self.settings = settings
        self.chunks = chunks
        self.vector_store = vector_store
        self.doc_ids = np.array([c.metadata["doc_id"] for c in chunks])
        self.bm25 = BM25Okapi([tokenize(c.metadata["title"] + " " + c.page_content) for c in chunks])
        self.by_id = {c.metadata["chunk_id"]: i for i, c in enumerate(chunks)}
        if settings.uses_embeddings and vector_store is None:
            raise ValueError("dense / hybrid retrieval needs a vector store")

    def _bm25(self, query: str, doc_filter: list[str] | None, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        if doc_filter:
            scores = np.where(np.isin(self.doc_ids, doc_filter), scores, -np.inf)
        order = np.argsort(-scores)[:n]
        return [int(i) for i in order if np.isfinite(scores[i]) and scores[i] > 0]

    def _dense(self, query: str, doc_filter: list[str] | None, n: int) -> list[int]:
        where = None
        if doc_filter:
            where = {"doc_id": doc_filter[0]} if len(doc_filter) == 1 else {"doc_id": {"$in": list(doc_filter)}}
        hits = self.vector_store.similarity_search(query, k=n, filter=where)
        return [self.by_id[h.metadata["chunk_id"]] for h in hits if h.metadata.get("chunk_id") in self.by_id]

    def retrieve(self, query: str, doc_filter: list[str] | None = None, k: int | None = None) -> list[Retrieved]:
        """Top-k passages. With several documents in the filter, each gets its own share of the k
        slots, so a comparison question sees evidence from every company it names."""
        k = k or self.settings.top_k
        if doc_filter and len(doc_filter) > 1:
            per_doc = max(3, -(-k // len(doc_filter)))
            lists = [self._retrieve_one(query, [d], per_doc) for d in doc_filter]
            merged = [r for group in zip(*[lst + [None] * (per_doc - len(lst)) for lst in lists]) for r in group if r]
            return merged
        return self._retrieve_one(query, doc_filter, k)

    def _retrieve_one(self, query: str, doc_filter: list[str] | None, k: int) -> list[Retrieved]:
        s = self.settings
        n = max(s.fetch_k, k)
        rankings = []
        if s.retrieval_mode in {"bm25", "hybrid"}:
            rankings.append(self._bm25(query, doc_filter, n))
        if s.retrieval_mode in {"dense", "hybrid"}:
            rankings.append(self._dense(query, doc_filter, n))
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        candidates = sorted(fused.items(), key=lambda kv: -kv[1])[:n]
        results = [Retrieved(self.chunks[i], score) for i, score in candidates]
        if s.reranker == "cross-encoder" and results:
            from .providers import get_reranker

            model = get_reranker(s.reranker_model)
            scores = model.predict([(query, r.doc.page_content) for r in results])
            results = [Retrieved(r.doc, float(sc)) for r, sc in sorted(zip(results, scores), key=lambda x: -x[1])]
        return results[:k]
