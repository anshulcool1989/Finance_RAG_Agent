import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import get_settings  # noqa: E402
from rag.ingest import load_chunks  # noqa: E402


@pytest.fixture(scope="session")
def settings():
    return get_settings(retrieval_mode="bm25", embedding_provider="none", llm_provider="none")


@pytest.fixture(scope="session")
def chunks(settings):
    return load_chunks(settings)
