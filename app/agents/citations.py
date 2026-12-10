"""Per-turn citation registry.

Every passage a tool shows the model gets a stable number [n] for the current
turn, so the model can cite it and the UI can map [n] back to doc + page.
"""
from __future__ import annotations

import re
import threading

from app.models import Hit

_CITE = re.compile(r"\[(\d+)\]")
# HTML artifacts contain code (e.g. `data[1]`) that must not be read as citations.
_ARTIFACT = re.compile(r"<artifact\b[^>]*>.*?(?:</artifact>|$)", re.S | re.I)


class CitationRegistry:
    def __init__(self) -> None:
        self._by_chunk: dict[str, int] = {}
        self._items: dict[int, dict] = {}
        self._lock = threading.Lock()  # tools may run concurrently (parallel tool calls)

    def register(self, hit: Hit) -> int:
        with self._lock:
            cid = hit.chunk.id
            if cid not in self._by_chunk:
                n = len(self._by_chunk) + 1
                self._by_chunk[cid] = n
                self._items[n] = {"n": n, **hit.citation()}
            return self._by_chunk[cid]

    def all(self) -> list[dict]:
        return [self._items[n] for n in sorted(self._items)]

    def cited_in(self, text: str) -> list[dict]:
        """Citations actually referenced in the answer, in numeric order."""
        used = {int(m) for m in _CITE.findall(_ARTIFACT.sub("", text))}
        return [self._items[n] for n in sorted(used) if n in self._items]


def strip_citations(text: str) -> str:
    """Remove [n] markers (used when replaying old answers as history, since
    numbers are only valid within the turn that produced them)."""
    parts, last = [], 0
    for m in _ARTIFACT.finditer(text):  # leave artifact code untouched
        parts += [_CITE.sub("", text[last : m.start()]), m.group(0)]
        last = m.end()
    parts.append(_CITE.sub("", text[last:]))
    return "".join(parts)


def format_hits(hits: list[Hit], registry: CitationRegistry) -> str:
    if not hits:
        return "No matching passages found."
    blocks = []
    for hit in hits:
        n = registry.register(hit)
        c = hit.chunk
        loc = f", page {c.page}" if c.page else ""
        blocks.append(f"[{n}] ({c.doc_name}{loc}; doc_id={c.doc_id})\n{c.text}")
    return "\n\n".join(blocks)
