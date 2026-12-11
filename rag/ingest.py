"""Ingestion: PDFs -> per-page text -> overlapping chunks (file + page metadata) -> indexes.

Chunks never cross a page boundary, so every chunk maps to exactly one PDF page and
citations can point at that page.

    python -m rag.ingest              # build chunks + vector index for the current settings
    python -m rag.ingest --rebuild    # throw away and rebuild
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import time

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Settings, get_settings
from .documents import load_catalog, read_pdf_pages

log = logging.getLogger(__name__)
MIN_PAGE_CHARS = 40  # skip blank / image-only pages


def chunk_documents(settings: Settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )
    chunks: list[Document] = []
    for doc in load_catalog(settings).values():
        path = settings.pdf_dir / doc.file
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `python scripts/fetch_pdfs.py`")
        pages = read_pdf_pages(path)
        for page_no, text in enumerate(pages, start=1):
            if len(text) < MIN_PAGE_CHARS:
                continue
            for i, piece in enumerate(splitter.split_text(text)):
                chunks.append(
                    Document(
                        page_content=piece,
                        metadata={
                            "chunk_id": f"{doc.id}:p{page_no}:c{i}",
                            "doc_id": doc.id,
                            "file": doc.file,
                            "company": doc.company,
                            "title": doc.title,
                            "page": page_no,
                            "page_count": len(pages),
                        },
                    )
                )
        log.info("%s: %d pages", doc.id, len(pages))
    return chunks


def embedding_text(chunk: Document) -> str:
    """Text that gets embedded: a short header gives each chunk its company context."""
    m = chunk.metadata
    return f"{m['title']} (page {m['page']})\n{chunk.page_content}"


def save_chunks(chunks: list[Document], settings: Settings) -> None:
    settings.chunk_file.parent.mkdir(parents=True, exist_ok=True)
    with settings.chunk_file.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"text": c.page_content, "metadata": c.metadata}, ensure_ascii=False) + "\n")


def load_chunks(settings: Settings, build_if_missing: bool = True) -> list[Document]:
    if not settings.chunk_file.exists():
        if not build_if_missing:
            raise FileNotFoundError(settings.chunk_file)
        save_chunks(chunk_documents(settings), settings)
    with settings.chunk_file.open(encoding="utf-8") as f:
        return [Document(page_content=r["text"], metadata=r["metadata"]) for r in map(json.loads, f)]


def build_vector_index(settings: Settings, chunks: list[Document], rebuild: bool = False):
    """Create (or open) the persistent Chroma collection for the configured embedding model."""
    from langchain_chroma import Chroma

    from .providers import get_embeddings

    if rebuild and settings.chroma_dir.exists():
        shutil.rmtree(settings.chroma_dir)
    store = Chroma(
        collection_name="finance_docs",
        embedding_function=get_embeddings(settings),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )
    existing = store._collection.count()
    if existing >= len(chunks):
        return store
    if existing:
        log.warning("Index has %d of %d chunks; rebuilding", existing, len(chunks))
        store.delete_collection()
        return build_vector_index(settings, chunks, rebuild=True)
    t0 = time.time()
    batch = 128
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        store.add_texts(
            texts=[embedding_text(c) for c in part],
            metadatas=[c.metadata for c in part],
            ids=[c.metadata["chunk_id"] for c in part],
        )
        log.info("embedded %d/%d", min(start + batch, len(chunks)), len(chunks))
    log.info("Vector index built in %.0fs at %s", time.time() - t0, settings.chroma_dir)
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true", help="rebuild chunks and vector index")
    parser.add_argument("--chunks-only", action="store_true", help="only write chunks (no embeddings)")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = get_settings(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    if args.rebuild and settings.chunk_file.exists():
        settings.chunk_file.unlink()
    chunks = load_chunks(settings)
    pages = {(c.metadata["doc_id"], c.metadata["page"]) for c in chunks}
    log.info("%d chunks from %d pages -> %s", len(chunks), len(pages), settings.chunk_file)
    if not args.chunks_only and settings.uses_embeddings:
        build_vector_index(settings, chunks, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
