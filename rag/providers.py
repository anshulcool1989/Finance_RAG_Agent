"""Model factories. Every provider is selected through Settings, so the same code runs on
OpenAI or fully open-source models (sentence-transformers embeddings + an open LLM served
through Hugging Face Inference Providers, Ollama, vLLM, etc.)."""
from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from .config import HF_ROUTER_URL, Settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class MissingCredentials(RuntimeError):
    pass


class QueryPrefixEmbeddings(Embeddings):
    """BGE models retrieve better when queries (not passages) carry an instruction prefix."""

    def __init__(self, inner: Embeddings, prefix: str):
        self.inner, self.prefix = inner, prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(self.prefix + text)


def _hf_token() -> str:
    return os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or ""


@lru_cache(maxsize=4)
def _embeddings(provider: str, model: str) -> Embeddings:
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise MissingCredentials("EMBEDDING_PROVIDER=openai needs OPENAI_API_KEY")
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model)
    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        inner = HuggingFaceEmbeddings(
            model_name=model,
            model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )
        return QueryPrefixEmbeddings(inner, BGE_QUERY_PREFIX) if "bge" in model.lower() else inner
    raise ValueError(f"Unknown EMBEDDING_PROVIDER {provider!r} (use huggingface, openai or none)")


def get_embeddings(settings: Settings) -> Embeddings:
    return _embeddings(settings.embedding_provider, settings.embedding_model)


def _supports_temperature(model: str) -> bool:
    m = model.lower()
    return not (m.startswith("gpt-5") or m.startswith("o1") or m.startswith("o3") or m.startswith("o4"))


def get_llm(settings: Settings, model: str | None = None, max_tokens: int = 700) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    provider, model = settings.llm_provider, model or settings.llm_model
    kwargs: dict = {"model": model, "max_tokens": max_tokens, "timeout": 90, "max_retries": 3}
    if _supports_temperature(model):
        kwargs["temperature"] = settings.temperature
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise MissingCredentials("LLM_PROVIDER=openai needs OPENAI_API_KEY")
        if settings.llm_base_url:
            kwargs["base_url"] = settings.llm_base_url
        return ChatOpenAI(**kwargs)
    if provider == "huggingface":
        token = _hf_token()
        if not token:
            raise MissingCredentials("LLM_PROVIDER=huggingface needs HF_TOKEN (a Hugging Face access token)")
        # Hugging Face Inference Providers expose an OpenAI-compatible chat endpoint.
        return ChatOpenAI(base_url=settings.llm_base_url or HF_ROUTER_URL, api_key=token, **kwargs)
    if provider == "openai_compatible":
        if not settings.llm_base_url:
            raise MissingCredentials("LLM_PROVIDER=openai_compatible needs LLM_BASE_URL (e.g. http://localhost:11434/v1)")
        return ChatOpenAI(base_url=settings.llm_base_url, api_key=os.getenv("LLM_API_KEY", "not-needed"), **kwargs)
    if provider == "none":
        raise MissingCredentials("No LLM configured: set OPENAI_API_KEY or HF_TOKEN (see .env.example)")
    raise ValueError(f"Unknown LLM_PROVIDER {provider!r}")


@lru_cache(maxsize=2)
def get_reranker(model: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model, max_length=512)
