from rag.documents import detect_docs, load_catalog
from rag.retriever import Retriever, tokenize


def test_every_chunk_has_one_page(chunks, settings):
    assert len(chunks) > 1000
    for c in chunks:
        m = c.metadata
        assert 1 <= m["page"] <= m["page_count"]
        assert m["doc_id"] in load_catalog(settings)
        assert len(c.page_content) <= settings.chunk_size


def test_chunk_ids_unique(chunks):
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_tokenize_normalises_indian_and_us_number_formats():
    assert "178650" in tokenize("₹ 1,78,650 crore")
    assert "178650" in tokenize("178,650")
    assert "17.0" in tokenize("rate 17.0%")


def test_detect_docs(settings):
    cat = load_catalog(settings)
    assert detect_docs("What was Apple's net income?", cat) == ["apple_10k_fy2026"]
    assert set(detect_docs("Compare Infosys and Bank of Maharashtra", cat)) == {
        "infosys_ar_fy2026",
        "bank_of_maharashtra_ar_fy2026",
    }
    assert detect_docs("What is the inflation outlook?", cat) == []


def test_bm25_finds_exact_page(chunks, settings):
    r = Retriever(settings, chunks)
    hits = r.retrieve("Apple effective tax rate 2026", doc_filter=["apple_10k_fy2026"], k=8)
    assert all(h.meta["doc_id"] == "apple_10k_fy2026" for h in hits)
    assert 31 in [h.meta["page"] for h in hits]


def test_gemini_provider_selected_from_key(monkeypatch):
    from rag.config import Settings

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    s = Settings()
    assert s.llm_provider == "gemini" and s.llm_model.startswith("gemini")
    from rag.providers import get_llm

    llm = get_llm(s)
    assert "generativelanguage.googleapis.com" in str(llm.openai_api_base)


def test_multi_doc_filter_balances_documents(chunks, settings):
    r = Retriever(settings, chunks)
    hits = r.retrieve("number of employees", doc_filter=["apple_10k_fy2026", "berkshire_ar_2025"], k=8)
    docs = [h.meta["doc_id"] for h in hits]
    assert docs.count("apple_10k_fy2026") >= 3 and docs.count("berkshire_ar_2025") >= 3
