# docs-rag

Ask questions about your own documents. A FastAPI service that indexes PDF, Word,
Markdown, text and HTML files and answers from them with citations. Everything runs
on your machine through [Ollama](https://ollama.com): no document text leaves it.

## Setup

1. Install Ollama and pull the two default models:

   ```bash
   brew install ollama
   ollama serve            # or open the Ollama app
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```

2. Install the project (Python 3.11+):

   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install -e '.[dev]'
   ```

## Use

Index a folder (recursive), single files, or URLs. Re-running skips unchanged files
and re-indexes changed ones:

```bash
.venv/bin/docs-rag ingest ~/Documents/notes report.pdf https://example.com/article
.venv/bin/docs-rag ask "What did the Q3 report say about churn?"
.venv/bin/docs-rag list
```

Run the server, then open http://127.0.0.1:8000 for the web UI (ask questions, see the
cited passages, add files). Interactive API docs are at http://127.0.0.1:8000/docs.

```bash
.venv/bin/docs-rag serve
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/health` | Is Ollama reachable, are the models pulled, document count |
| POST | `/documents` | Upload one or more files (multipart field `files`) |
| POST | `/documents/url` | Fetch and index a web page: `{"url": "..."}` |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{id}` | Remove a document |
| POST | `/search` | Retrieval only: `{"query": "...", "top_k": 5}` |
| POST | `/ask` | Answer with sources: `{"question": "...", "stream": false}` |

```bash
curl -F files=@report.pdf -F files=@notes.md http://127.0.0.1:8000/documents
curl -s http://127.0.0.1:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What did the report conclude?"}'
```

With `"stream": true`, `/ask` returns newline-delimited JSON: a `sources` event, then
`token` events, then `done`.

## Configuration

Set `RAG_*` environment variables or copy `.env.example` to `.env`. The ones you are
most likely to change:

- `RAG_CHAT_MODEL` (default `llama3.2`): any Ollama chat model. A larger one gives
  better answers if your machine can run it.
- `RAG_EMBED_MODEL` (default `nomic-embed-text`). The index is tied to the embedding
  model that built it; after changing it run `docs-rag reset` and ingest again. If the
  new model does not use nomic's task prefixes, set `RAG_EMBED_DOCUMENT_PREFIX` and
  `RAG_EMBED_QUERY_PREFIX` to empty.
- `RAG_DATA_DIR` (default `data`): where the SQLite index lives.
- `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` (characters), `RAG_TOP_K`.

## How it works

`parsers.py` extracts text (PDFs page by page, so citations carry page numbers) →
`chunking.py` packs paragraphs into overlapping chunks → `ollama.py` embeds them →
`store.py` keeps text and unit-normalised vectors in SQLite and searches by exact
cosine similarity → `service.py` puts the top chunks into a prompt that tells the model
to answer only from them and cite `[n]`.

## Limits

- Scanned PDFs have no text layer and are rejected; run OCR on them first.
- The API has no authentication and binds to `127.0.0.1`. Do not expose it on a
  network as it is: `/documents/url` makes the server fetch any URL it is given.
- Search is a brute-force scan held in memory, which suits a personal collection
  (hundreds of thousands of chunks), not millions.
- Uploads are identified by file name, folder ingests by absolute path.

## Development

```bash
.venv/bin/pytest
.venv/bin/ruff check .
```

Tests use a fake model backend and do not need Ollama.
