from app.models import Chunk, Hit
from app.retrieval.bm25 import BM25Index, tokenize
from app.retrieval.hybrid import reciprocal_rank_fusion


def _chunk(cid: str, text: str = "", doc: str = "d") -> Chunk:
    return Chunk(id=cid, text=text, doc_id=doc, doc_name=doc, source=doc, page=0, chunk_idx=0)


def test_rrf_rewards_agreement():
    a, b, c = _chunk("a"), _chunk("b"), _chunk("c")
    fused = reciprocal_rank_fusion(
        {"vector": [Hit(a, 0.9), Hit(b, 0.8)], "bm25": [Hit(b, 12.0), Hit(c, 3.0)]}
    )
    # b appears in both lists, so it should win even though it is 2nd in vector search.
    assert [h.chunk.id for h in fused] == ["b", "a", "c"]
    assert fused[0].ranks == {"vector": 2, "bm25": 1}


def test_rrf_empty():
    assert reciprocal_rank_fusion({"vector": [], "bm25": []}) == []


def test_tokenize_drops_stopwords():
    assert tokenize("The Heron X2 is a drone!") == ["heron", "x2", "drone"]


def test_bm25_search_and_filter():
    idx = BM25Index(
        [
            _chunk("1", "battery charge cycles lipo", "spec"),
            _chunk("2", "vacation days carry over", "handbook"),
            _chunk("3", "battery stipend for home office", "handbook"),
        ]
    )
    assert idx.search("battery cycles", 5)[0].chunk.id == "1"
    assert [h.chunk.id for h in idx.search("battery", 5, doc_ids=["handbook"])] == ["3"]
    assert idx.search("the", 5) == []  # only stopwords


def test_bm25_empty_index():
    assert BM25Index().search("anything", 5) == []


def test_hybrid_end_to_end(retriever):
    docs = {d.doc_name: d for d in retriever.list_docs()}
    assert set(docs) == {
        "northwind_handbook.md",
        "heron_x2_spec.md",
        "incident_report_2026_03.md",
    }
    hits = retriever.search("How many vacation days do employees get?")
    assert hits[0].chunk.doc_name == "northwind_handbook.md"
    assert "27 days" in " ".join(h.chunk.text for h in hits)

    spec = docs["heron_x2_spec.md"].doc_id
    hits = retriever.search("vacation", doc_ids=[spec])
    assert all(h.chunk.doc_id == spec for h in hits)


def test_reingest_is_idempotent(retriever):
    from pathlib import Path

    from app.ingestion.pipeline import ingest_file

    before = retriever.store.count()
    ingest_file(Path("samples/heron_x2_spec.md"), retriever=retriever)
    assert retriever.store.count() == before


def test_delete_doc(retriever):
    doc = retriever.list_docs()[0]
    retriever.store.delete_doc(doc.doc_id)
    retriever.refresh()
    assert doc.doc_id not in {d.doc_id for d in retriever.list_docs()}
    assert all(h.chunk.doc_id != doc.doc_id for h in retriever.bm25.search("the drone", 50))
