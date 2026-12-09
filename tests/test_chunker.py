import pytest

from app.ingestion.chunker import split_text


def test_empty_text():
    assert split_text("   \n ") == []


def test_short_text_single_chunk():
    assert split_text("hello world", chunk_size=100, chunk_overlap=10) == ["hello world"]


def test_chunks_respect_size():
    text = " ".join(f"word{i}" for i in range(2000))
    chunks = split_text(text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_no_content_lost():
    text = "\n\n".join(f"Paragraph {i}. " + "Sentence here. " * 10 for i in range(20))
    chunks = split_text(text, chunk_size=300, chunk_overlap=0)
    joined = " ".join(chunks)
    for i in range(20):
        assert f"Paragraph {i}." in joined


def test_overlap_shares_text_between_neighbours():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = split_text(text, chunk_size=100, chunk_overlap=30)
    for a, b in zip(chunks, chunks[1:]):
        assert a.split()[-1] in b.split()


def test_prefers_paragraph_boundaries():
    para = "x" * 90
    text = f"{para}\n\n{para}\n\n{para}"
    chunks = split_text(text, chunk_size=100, chunk_overlap=0)
    assert chunks == [para, para, para]


def test_giant_word_hard_split():
    chunks = split_text("a" * 250, chunk_size=100, chunk_overlap=0)
    assert [len(c) for c in chunks] == [100, 100, 50]


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_params(size, overlap):
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=size, chunk_overlap=overlap)
