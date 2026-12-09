"""Recursive character text splitter, written from scratch.

Strategy:
1. Recursively split text on the "largest" separator that occurs
   (paragraph -> line -> sentence -> word -> character) until every piece
   fits in `chunk_size`.
2. Greedily merge adjacent pieces back together up to `chunk_size`,
   carrying over trailing pieces (up to `chunk_overlap` chars) into the
   next chunk so context isn't lost at boundaries.
"""
from __future__ import annotations

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]


def _split_keep_sep(text: str, sep: str) -> list[str]:
    parts = text.split(sep)
    # Re-attach the separator so no characters are lost.
    return [p + sep for p in parts[:-1]] + [parts[-1]]


def _split_recursive(text: str, size: int, separators: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    sep = next((s for s in separators if s == "" or s in text), "")
    if sep == "":
        return [text[i : i + size] for i in range(0, len(text), size)]
    remaining = separators[separators.index(sep) + 1 :]
    out: list[str] = []
    for part in _split_keep_sep(text, sep):
        if not part:
            continue
        if len(part) <= size:
            out.append(part)
        else:
            out.extend(_split_recursive(part, size, remaining))
    return out


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    window: list[str] = []
    window_len = 0
    for piece in pieces:
        if window and window_len + len(piece) > size:
            chunks.append("".join(window))
            # Drop pieces from the front until we're within the overlap budget
            # and there's room for the incoming piece.
            while window and (window_len > overlap or window_len + len(piece) > size):
                window_len -= len(window.pop(0))
        window.append(piece)
        window_len += len(piece)
    if window:
        chunks.append("".join(window))
    return [c.strip() for c in chunks if c.strip()]


def split_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    separators: list[str] | None = None,
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")
    if not text.strip():
        return []
    pieces = _split_recursive(text, chunk_size, separators or DEFAULT_SEPARATORS)
    return _merge(pieces, chunk_size, chunk_overlap)
