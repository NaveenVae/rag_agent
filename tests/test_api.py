import json

import pytest
from fastapi.testclient import TestClient

from app import llm
from app.api.main import app
from tests.fakes import ScriptedLLM, text_turn, tool_call_turn


@pytest.fixture
def client():
    return TestClient(app)


def upload(client, name="heron_x2_spec.md"):
    with open(f"samples/{name}", "rb") as f:
        return client.post("/api/documents", files=[("files", (name, f, "text/markdown"))])


def sse_events(resp):
    return [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert set(body["engines"]) == {"scratch", "langgraph", "rag"}


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "DocChat" in r.text


def test_upload_list_delete(client):
    r = upload(client)
    assert r.status_code == 201
    [doc] = r.json()
    assert doc["doc_name"] == "heron_x2_spec.md" and doc["num_chunks"] > 0

    assert [d["doc_id"] for d in client.get("/api/documents").json()] == [doc["doc_id"]]
    assert client.delete(f"/api/documents/{doc['doc_id']}").status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{doc['doc_id']}").status_code == 404


def test_upload_rejects_unsupported_type(client):
    r = client.post("/api/documents", files=[("files", ("evil.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 415


def test_upload_rejects_empty_document(client):
    r = client.post("/api/documents", files=[("files", ("empty.txt", b"   ", "text/plain"))])
    assert r.status_code == 422


def test_chat_streams_events(client, monkeypatch):
    upload(client)
    monkeypatch.setattr(
        llm,
        "achat_stream",
        ScriptedLLM(
            tool_call_turn(("search_documents", {"query": "battery cycles"})),
            text_turn("Rated for 400 cycles [1]."),
        ),
    )
    r = client.post("/api/chat", json={"question": "Battery life?", "engine": "scratch"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r)
    assert [e["type"] for e in events][:2] == ["tool_call", "tool_result"]
    assert events[-1]["type"] == "done"
    [cites] = [e for e in events if e["type"] == "citations"]
    assert cites["citations"][0]["doc_name"] == "heron_x2_spec.md"


def test_chat_errors_are_streamed(client, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError("model exploded")
        yield  # pragma: no cover

    monkeypatch.setattr(llm, "achat_stream", boom)
    events = sse_events(client.post("/api/chat", json={"question": "hi", "engine": "scratch"}))
    assert events[-2] == {"type": "error", "message": "model exploded"}
    assert events[-1] == {"type": "done"}


def test_chat_validates_engine(client):
    assert client.post("/api/chat", json={"question": "hi", "engine": "nope"}).status_code == 422
