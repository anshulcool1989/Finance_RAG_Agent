from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.chain import NOT_FOUND, RAGPipeline, build_answer
from rag.documents import load_catalog
from rag.retriever import Retriever


def _pipeline(settings, chunks, responses):
    return RAGPipeline(settings, Retriever(settings, chunks), FakeListChatModel(responses=responses))


def test_citations_map_to_pages(settings, chunks):
    p = _pipeline(settings, chunks, ["Net sales were $478,834 million [S1]. Bogus tag [S99]."])
    ans = p.ask("What were Apple's total net sales in fiscal 2026?")
    assert ans.doc_filter == ["apple_10k_fy2026"]
    assert [c.tag for c in ans.cited] == ["S1"]
    assert ans.cited[0].url.endswith(f"#page={ans.cited[0].page}")
    assert "[S99]" not in ans.text and "[S1]" in ans.text
    assert not ans.not_found and not ans.uncited


def test_not_found_and_uncited(settings, chunks):
    retriever = Retriever(settings, chunks)
    results = retriever.retrieve("Apple revenue", k=3)
    cat = load_catalog(settings)
    nf = build_answer("q", "Not found in the provided documents.", results, cat)
    assert nf.not_found and nf.text == NOT_FOUND and not nf.cited
    unc = build_answer("q", "Revenue grew a lot.", results, cat)
    assert unc.uncited and not unc.not_found
