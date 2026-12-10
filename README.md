# DocChat: agentic RAG over your documents

Upload PDFs, Markdown, text, or web pages, then chat with them. Every answer cites the exact passage and page it came from.

The same tool-using agent is built **twice**:

1. **From scratch:** a hand-written tool-calling loop on the raw OpenAI API.
2. **With LangGraph:** a `StateGraph` with an agent node, a `ToolNode`, and conditional routing.

A **basic RAG** baseline (retrieve once, then answer) is also included. You can switch between all three engines in the UI and compare them with the evaluation harness.

## Features

- **Hybrid retrieval:** dense vectors (OpenAI embeddings in ChromaDB) plus BM25 keyword search, merged with Reciprocal Rank Fusion
- **A chunker written from scratch:** recursive splitting on paragraphs, then lines, sentences, and words, with overlap. Chunks never cross page boundaries, so page citations stay exact.
- **An agent that decides what to do:** it can search several times, rephrase queries, limit a search to specific documents, list the documents, or summarize a whole document (map-reduce)
- **Grounded answers:** citations like `[n]` link to the source passage, and the agent says so when the documents don't contain the answer
- **Streaming UI:** tokens stream live, a step trace shows each tool call, and you can click a citation to read the source passage
- **Artifacts:** ask for a chart, diagram, or timeline and the agent writes a self-contained HTML/canvas page that renders live in a side panel (sandboxed iframe, network blocked by CSP), with Preview/Code tabs, copy, and download
- **Evaluation:** retrieval hit@k and MRR, plus LLM-as-judge scores for correctness and groundedness, comparing all three engines

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF / MD / TXT / HTML / URL] --> B[Loaders<br/>keep page numbers]
        B --> C[Recursive chunker]
        C --> D[OpenAI embeddings]
    end
    D --> E[(ChromaDB)]
    E -. rebuilt from .-> F[(BM25 index)]

    subgraph Retrieval
        E --> G[Vector search]
        F --> H[Keyword search]
        G --> I[Reciprocal Rank Fusion]
        H --> I
    end

    subgraph Engines
        J[Basic RAG]
        K[Scratch agent]
        L[LangGraph agent]
    end
    I --> T[Shared tools<br/>search · list · summarize]
    T --> K
    T --> L
    I --> J

    J & K & L --> M[FastAPI SSE] --> N[Web UI]
```

### How the agent works

The from-scratch agent ([app/agents/scratch_agent.py](app/agents/scratch_agent.py)) is essentially this loop:

```
messages = [system, ...history, user]
repeat up to max_steps:
    response = model(messages, tools)      # streamed; tool-call fragments reassembled
    if no tool calls → final answer, stop
    run each tool → append role="tool" results
on the last step: tool_choice="none" forces an answer
```

The LangGraph version ([app/agents/langgraph_agent.py](app/agents/langgraph_agent.py)) expresses the same loop as a graph:

```
START → agent ──tools_condition──▶ tools ─┐
          ▲                               │
          └───────────────────────────────┘
          └─(no tool calls)──▶ END
```

Both agents use the **same tool definitions** ([app/agents/tools.py](app/agents/tools.py)). Each tool is a Python function with a pydantic argument model. That single definition produces the OpenAI JSON schema for the scratch agent and a LangChain `StructuredTool` for LangGraph.

| | From scratch | LangGraph |
|---|---|---|
| Control loop | `for step in range(max_steps)` | Graph edges + `tools_condition` |
| Message bookkeeping | Manual (`assistant` + `tool` messages) | `MessagesState` + `add_messages` reducer |
| Tool execution | `run_tool()` in a thread | Prebuilt `ToolNode` |
| Streaming | Reassemble tool-call deltas by index | `stream_mode=["messages", "updates"]` |
| Step limit | Loop bound + `tool_choice="none"` | `steps` field in custom state + `tool_choice="none"` |

### Citations

Each passage a tool returns gets a number for the current turn, such as `[3]`. The number comes from a per-turn `CitationRegistry` ([app/agents/citations.py](app/agents/citations.py)). The model cites these numbers. When the answer is finished, only the passages it actually cited are sent to the UI, together with the document name, page, and text.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 automatically.

```bash
cp .env.example .env          # then put your OPENAI_API_KEY in .env
uv sync
uv run uvicorn app.api.main:app --reload
```

Open http://localhost:8000 and upload the files in `samples/`. They describe a fictional company, so the model can't answer from its own knowledge. Then try:

- *How long can the Heron X2 fly, and how does that compare to the X1?*
- *What caused the loss-of-link incident and what was done about it?*
- *What dental insurance does Northwind offer?* The agent should say this isn't in the documents.

### Azure OpenAI and other OpenAI-compatible endpoints

Set these in `.env`. `CHAT_MODEL` is the deployment name:

```bash
OPENAI_API_KEY=<azure key>
OPENAI_BASE_URL=https://<resource>.services.ai.azure.com/openai/v1
CHAT_MODEL=<chat deployment>
EMBEDDING_MODEL=<embedding deployment>
CHAT_TEMPERATURE=default   # for models that reject temperature=0 (e.g. reasoning models)
CHAT_REASONING_EFFORT=none # if the model rejects tool calls with reasoning on /chat/completions
```

If that endpoint has no embedding deployment, give embeddings their own credentials. With only `EMBEDDING_API_KEY` set, embeddings go to api.openai.com:

```bash
EMBEDDING_API_KEY=sk-...
EMBEDDING_BASE_URL=        # optional
```

Changing the embedding model invalidates the existing index, so delete `data/` and re-upload your documents.

### CLI

```bash
uv run python -m app.ingestion.pipeline samples/*.md        # ingest
uv run python -m app.ingestion.pipeline --query "battery cycles"   # inspect hybrid search
```

### Docker

```bash
docker build -t docchat .
docker run -p 8000:8000 --env-file .env -v docchat-data:/data docchat
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Config status and available engines |
| `GET` | `/api/documents` | List indexed documents |
| `POST` | `/api/documents` | Upload files (multipart, field `files`) |
| `POST` | `/api/documents/url` | Index a web page: `{"url": "..."}` |
| `DELETE` | `/api/documents/{doc_id}` | Remove a document |
| `POST` | `/api/chat` | `{"question", "history", "engine": "scratch" \| "langgraph" \| "rag"}`. Returns an SSE stream of `token`, `tool_call`, `tool_result`, `citations`, `error`, and `done` events. |

Interactive docs are at http://localhost:8000/docs.

## Evaluation

```bash
uv run python eval/run_eval.py --retrieval-only   # cheap: embeddings only
uv run python eval/run_eval.py                    # all engines + LLM judge
```

[eval/dataset.jsonl](eval/dataset.jsonl) has 20 questions over the sample docs. They cover single facts, multi-hop questions that need more than one search, and **unanswerable** questions that the system should decline. The script uses its own data directory (`eval/.data`) and writes full per-question results to `eval/results.json`.

Results (fill in after running):

| engine | correct | grounded | cited | avg tool calls | avg latency (s) |
|---|---|---|---|---|---|
| rag | | | | | |
| scratch | | | | | |
| langgraph | | | | | |

## Tests

```bash
uv run pytest
```

The tests never call OpenAI. Embeddings come from a deterministic hashed bag of words, and chat models are scripted fakes that replay streamed responses, including tool-call fragments. That lets the agent loops, the LangGraph graph, the SSE API, and retrieval all be tested offline.

## Project layout

```
app/
  config.py            settings (.env)
  llm.py               OpenAI wrapper: chat, streaming, batched embeddings
  models.py            Chunk / Hit / DocumentInfo
  rag.py               baseline single-shot RAG
  ingestion/           loaders, chunker, pipeline (+ CLI)
  retrieval/           Chroma store, BM25, hybrid RRF
  agents/              tools, prompts, citations, scratch agent, LangGraph agent
  api/                 FastAPI app + routes
web/                   vanilla JS/CSS chat UI (no build step)
eval/                  dataset + evaluation script
samples/               fictional demo documents
tests/                 offline test suite with fakes
```

## Design decisions

- **Chroma is the single source of truth.** The BM25 index is rebuilt from Chroma in memory at startup and after every change, so the two retrievers can't drift apart. That is fine for personal-scale document sets. For large corpora you would use a search engine with native hybrid search.
- **RRF instead of score blending.** Cosine similarity and BM25 scores are on different scales. RRF uses only ranks, so nothing needs calibrating.
- **Content-hash document IDs.** Re-uploading the same file replaces it instead of creating duplicates.
- **Tool errors go back to the model as text,** for example an invalid `doc_id`. The model can then recover by calling `list_documents` instead of the whole turn crashing.
- **The server is stateless.** The client sends the chat history, so you can switch engines in the middle of a conversation. Citation markers are stripped from history because `[n]` only means something within the turn that produced it.

## Roadmap

- [ ] Cross-encoder or LLM reranking of fused candidates
- [ ] Query rewriting for follow-up questions using chat history
- [ ] Multi-agent LangGraph mode: a router that hands off to a summarizer or a QA agent
- [ ] Persistent conversations with a LangGraph checkpointer
- [ ] OCR for scanned PDFs
