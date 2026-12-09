"""Document loaders. Each returns a list of (page_number, text) tuples.

page_number is 1-based for paginated sources (PDF) and 0 for sources
without pages (text, markdown, web pages).
"""
from __future__ import annotations

import re
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

Page = tuple[int, str]

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".csv", ".json", ".py"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".html", ".htm"}


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: Path) -> list[Page]:
    reader = PdfReader(str(path))
    pages = [(i + 1, _clean(p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    return [(n, t) for n, t in pages if t]


def load_text(path: Path) -> list[Page]:
    return [(0, _clean(path.read_text(encoding="utf-8", errors="replace")))]


def html_to_text(html: str) -> tuple[str, str]:
    """Return (title, main text) from an HTML document."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "form"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    root = soup.find("main") or soup.find("article") or soup.body or soup
    return title, _clean(root.get_text("\n"))


def load_html(path: Path) -> list[Page]:
    _, text = html_to_text(path.read_text(encoding="utf-8", errors="replace"))
    return [(0, text)]


def load_url(url: str) -> tuple[str, list[Page]]:
    """Fetch a web page. Returns (title, pages)."""
    resp = httpx.get(
        url, follow_redirects=True, timeout=20, headers={"User-Agent": "docchat/0.1"}
    )
    resp.raise_for_status()
    title, text = html_to_text(resp.text)
    return title or url, [(0, text)]


def load_file(path: Path) -> list[Page]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".html", ".htm"}:
        return load_html(path)
    if suffix in TEXT_SUFFIXES:
        return load_text(path)
    raise ValueError(f"Unsupported file type: {suffix}")
