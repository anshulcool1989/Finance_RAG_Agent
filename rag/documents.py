"""The document catalog (data/documents.json) and page-level PDF access."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pypdfium2 as pdfium

from .config import Settings


@dataclass(frozen=True)
class DocInfo:
    id: str
    file: str
    company: str
    title: str
    period: str
    source_url: str
    aliases: tuple[str, ...]

    def page_url(self, page: int) -> str:
        """Link to the official PDF opened at a page (the #page fragment works in browser PDF viewers)."""
        return f"{self.source_url}#page={page}"


@lru_cache(maxsize=4)
def _load_catalog(path: str) -> tuple[DocInfo, ...]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(DocInfo(**{**d, "aliases": tuple(d.get("aliases", []))}) for d in raw)


def load_catalog(settings: Settings) -> dict[str, DocInfo]:
    return {d.id: d for d in _load_catalog(str(settings.data_dir / "documents.json"))}


def detect_docs(question: str, catalog: dict[str, DocInfo]) -> list[str]:
    """Doc ids whose company name or alias appears in the question (whole-word match)."""
    q = question.lower()
    hits = []
    for doc in catalog.values():
        names = {doc.company.lower(), doc.company.lower().split()[0], *doc.aliases}
        if any(re.search(rf"\b{re.escape(n)}\b", q) for n in names if n):
            hits.append(doc.id)
    return hits


def clean_page_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("￾", "-").replace("­", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_pdf_pages(pdf_path: Path) -> list[str]:
    """Text of every page, index 0 = PDF page 1."""
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        pages = []
        for i in range(len(pdf)):
            page = pdf[i]
            textpage = page.get_textpage()
            pages.append(clean_page_text(textpage.get_text_range()))
            textpage.close()
            page.close()
        return pages
    finally:
        pdf.close()


def render_page_png(pdf_path: Path, page: int, scale: float = 1.4) -> bytes:
    """PNG bytes of one PDF page (1-based), for showing the cited page in the UI."""
    import io

    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        image = pdf[page - 1].render(scale=scale).to_pil()
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        pdf.close()
