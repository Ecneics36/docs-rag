# docs-rag

Ask questions about your own documents. A FastAPI service that indexes PDF, Word,
Markdown, text and HTML files and answers from them with citations. By default
everything runs on your machine through [Ollama](https://ollama.com) and no document
text leaves it. You can switch between chat models per question (see
[Choosing a chat model](#choosing-a-chat-model)).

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
| GET | `/models` | Chat models you can switch between |
| GET | `/map` | Every indexed passage as a point on a 2D map of the library |
| GET | `/health` | Is Ollama reachable, are the models pulled, document count |
| POST | `/documents` | Upload one or more files (multipart field `files`) |
| POST | `/documents/url` | Fetch and index a web page: `{"url": "..."}` |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{id}` | Remove a document |
| POST | `/search` | Retrieval only: `{"query": "...", "top_k": 5}` |
| POST | `/ask` | Answer with sources: `{"question": "...", "model": null, "stream": false}` |

```bash
curl -F files=@report.pdf -F files=@notes.md http://127.0.0.1:8000/documents
curl -s http://127.0.0.1:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What did the report conclude?"}'
```

With `"stream": true`, `/ask` returns newline-delimited JSON: `step` events (each stage
starting and finishing, with timings), a `sources` event, `thinking` events (when
`"think": true` and the model can reason), `token` events (`p` is the model's confidence
in that piece), `stats`, then `done`. An `error` event ends the stream early.

## Questions about the files themselves

Besides what your documents say, you can ask about the files: "which is the largest
file?", "how many PDFs do I have?", "what's in the Taxes folder?", "what are my newest
documents?". Two things make that work:

- Every question carries a short overview of the library (file counts by type, total
  size, the largest and most recently modified files).
- The chat model is first asked, as structured output, whether the question is about
  the files and which lookup answers it (filter by type, name or folder; sort by size,
  modified date, pages or name). The lookup runs in code, so counts and sizes are
  exact; the model only words the answer. This adds one short model call per question.

File size and modified date are recorded at ingest. Documents indexed before this
existed show "size unknown" until you run `docs-rag ingest` on the same folder again;
that only records the facts and does not re-index unchanged files. Uploads and URLs
have a size but no modified date. Page counts are for PDFs.

## Watching an answer being made

The web page shows what is actually happening while a question is answered. Nothing
in it is decorative: every element is driven by an event from the server.

- **Steps with timings**: reading the question (embedding it), searching the library,
  checking whether it is a question about the files, writing the answer.
- **A map of your library**: every indexed passage is a dot, placed so that passages
  about similar things sit close together. Dots are colored by top-level folder: the
  six largest folders get a color each and the rest share gray. Point at a folder
  under the map to pick it out, or click to keep it picked out. Your question lands on the map and lines
  run to the passages that were handed to the model. The map is the embeddings
  flattened from hundreds of dimensions to two (their two principal components), so
  it shows neighbourhoods, not exact distances; the match scores stay exact.
- **The model's reasoning**, when "Show the model's reasoning" is ticked: the one line
  it is thinking right now, a pulse on the map each time it mentions a passage, and a
  one-line summary at the end. The full text is folded away under "Full reasoning". Only reasoning models expose this (Gemma 4 and Qwen 3.8 here, not
  Llama 3.2), and thinking first makes the answer slower. `docs-rag ask --think` does
  the same in the terminal.
- **Uncertain words**: tick "Shade uncertain words" to tint each piece of the answer by
  how unsure the model was when it chose it. This is the model's own word-by-word
  probability, a hint about where to double-check, not a measure of truth.
- **Speed**: tokens written, tokens per second, and how much of your documents the
  model read.

## Choosing a chat model

`models.toml` lists the chat models you can switch between: in the web UI's Model
dropdown, with `docs-rag ask -m <id> "..."`, or with `"model": "<id>"` in `POST /ask`.
`docs-rag models` shows them. `RAG_CHAT_MODEL` sets the default.

The shipped list is local-only. Embeddings and the index always stay local, whatever
the chat model.

A model is "hosted" when it is not reached on this machine: an Ollama tag ending in
`:cloud`, or an OpenAI-compatible API on another host. **A hosted model receives your
question and the retrieved excerpts of your documents.** The app works this out from
`models.toml`, labels such models, and names the receiving host in the UI and CLI
before you ask.

To add a model, add a `[[model]]` block:

- Any Ollama model, for example a larger local one: `provider = "ollama"`,
  `model = "<ollama tag>"`, then `ollama pull` it.
- Any OpenAI-compatible API, including local servers such as LM Studio or llama.cpp:
  `provider = "openai"`, `base_url`, `model`, and `api_key_env` naming the variable
  that holds the key. Keys go in `.env`, never in `models.toml`.

## Configuration

Set `RAG_*` environment variables or copy `.env.example` to `.env`. The ones you are
most likely to change:

- `RAG_CHAT_MODEL` (default `llama3.2`): the default chat model, as an id from
  `models.toml` or any Ollama model name. A larger local one gives better answers if
  your machine can run it.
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
to answer only from them and cite `[n]` → `models.py` sends it to the chosen chat model.
`files.py` adds the facts about the files themselves. `/ask` streams each of these stages as it
happens, which is what the web page draws.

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
