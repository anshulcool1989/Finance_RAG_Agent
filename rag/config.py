"""Runtime settings, read from environment variables (or a .env file).

Streamlit Cloud / HF Spaces secrets are copied into the environment by app.py
before this module is used, so one mechanism covers local and deployed runs.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_LLM_MODELS = {
    "openai": "gpt-4.1-mini",
    "huggingface": "meta-llama/Llama-3.3-70B-Instruct",
    "gemini": "gemini-3.5-flash",
    "openai_compatible": "llama3.1",
}
DEFAULT_EMBEDDING_MODELS = {
    "huggingface": "BAAI/bge-small-en-v1.5",
    "openai": "text-embedding-3-small",
    "gemini": "gemini-embedding-001",
    "none": "",
}
HF_ROUTER_URL = "https://router.huggingface.co/v1"
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _bool(name: str, default: bool) -> bool:
    value = _env(name)
    return default if not value else value.lower() in {"1", "true", "yes", "on"}


def _default_llm_provider() -> str:
    if _env("OPENAI_API_KEY"):
        return "openai"
    if _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY"):
        return "gemini"
    if _env("HF_TOKEN") or _env("HUGGINGFACEHUB_API_TOKEN"):
        return "huggingface"
    return "none"


@dataclass(frozen=True)
class Settings:
    # Generation
    llm_provider: str = field(default_factory=_default_llm_provider)
    llm_model: str = ""
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL"))
    temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0")))
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL"))
    # Embeddings and retrieval
    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "huggingface"))
    embedding_model: str = ""
    retrieval_mode: str = field(default_factory=lambda: _env("RETRIEVAL_MODE", "hybrid"))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "8")))
    fetch_k: int = field(default_factory=lambda: int(_env("FETCH_K", "24")))
    reranker: str = field(default_factory=lambda: _env("RERANKER", "none"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "BAAI/bge-reranker-base"))
    auto_doc_filter: bool = field(default_factory=lambda: _bool("AUTO_DOC_FILTER", True))
    # Chunking (characters; ~4 chars per token for English financial text)
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "1800")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "250")))
    # Paths
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", str(ROOT / "index"))))

    def __post_init__(self) -> None:
        if not self.llm_model:
            object.__setattr__(self, "llm_model", _env("LLM_MODEL", DEFAULT_LLM_MODELS.get(self.llm_provider, "")))
        if not self.embedding_model:
            object.__setattr__(
                self,
                "embedding_model",
                _env("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODELS.get(self.embedding_provider, "")),
            )
        if self.retrieval_mode not in {"hybrid", "dense", "bm25"}:
            raise ValueError(f"RETRIEVAL_MODE must be hybrid, dense or bm25, got {self.retrieval_mode!r}")
        if self.embedding_provider == "none" and self.retrieval_mode != "bm25":
            object.__setattr__(self, "retrieval_mode", "bm25")

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def uses_embeddings(self) -> bool:
        return self.retrieval_mode in {"hybrid", "dense"}

    @property
    def index_name(self) -> str:
        """Index folder name: one per embedding model + chunking, so runs never mix vectors."""
        model = self.embedding_model.replace("/", "_").replace(":", "_") or "none"
        return f"{self.embedding_provider}-{model}-c{self.chunk_size}-o{self.chunk_overlap}"

    @property
    def chunk_file(self) -> Path:
        return self.index_dir / f"chunks-c{self.chunk_size}-o{self.chunk_overlap}.jsonl"

    @property
    def chroma_dir(self) -> Path:
        return self.index_dir / "chroma" / self.index_name

    def with_overrides(self, **kwargs) -> "Settings":
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        if "llm_provider" in kwargs and "llm_model" not in kwargs:
            kwargs["llm_model"] = ""
        if "embedding_provider" in kwargs and "embedding_model" not in kwargs:
            kwargs["embedding_model"] = ""
        return replace(self, **kwargs)

    def describe(self) -> dict:
        return {
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "embedding_provider": self.embedding_provider if self.uses_embeddings else "none",
            "embedding_model": self.embedding_model if self.uses_embeddings else "",
            "retrieval_mode": self.retrieval_mode,
            "top_k": self.top_k,
            "fetch_k": self.fetch_k,
            "reranker": self.reranker,
            "auto_doc_filter": self.auto_doc_filter,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }


def get_settings(**overrides) -> Settings:
    return Settings().with_overrides(**overrides) if overrides else Settings()
