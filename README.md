# docs-rag

[![CI](https://github.com/Ecneics36/docs-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Ecneics36/docs-rag/actions/workflows/ci.yml)

Ask questions about your own documents. A FastAPI service that indexes PDF, Word,
Markdown, text and HTML files and answers from them with citations. By default
everything runs on your machine through [Ollama](https://ollama.com) and no document
text leaves it. You can switch between chat models per question (see
[Choosing a chat model](#choosing-a-chat-model)).

<img src="docs/live-view.gif" width="600"
     alt="Animation of a question being answered: the question is typed, four timed steps tick off, the question lands on a map of the library with one dot per passage colored by folder, lines run to the passages given to the model, and the cited answer streams in below">

The page shows each answer being made: the steps with their timings, a map of the
library where the question lands next to the passages it matched, then the answer
with its sources (recorded on a small sample library with a local Llama 3.2). See
[Watching an answer being made](#watching-an-answer-being-made) and
[How it works](#how-it-works).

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
`files.py` adds the facts about the files themselves. `/ask` streams each of these
stages as it happens, which is what the web page draws.

The decisions behind that, and what each one costs:

- **One SQLite file, no vector database.** Vectors are stored as rows and loaded into
  one in-memory matrix, so a search is a single matrix product and is exact. The
  matrix is rebuilt only when SQLite's `PRAGMA data_version` says another process
  changed the file, which is how the server notices an ingest run from the terminal.
  The cost is memory and a linear scan; see [Limits](#limits).
- **Exact numbers come from code, not the model.** For questions about the files, the
  model only chooses a lookup, returned as structured output against a JSON schema
  and never parsed out of prose. The lookup runs in Python, so a count or a size is
  never something the model guessed. The cost is one extra short model call.
- **One event stream drives everything.** `RagService.ask_events` is a generator of
  typed events (steps, sources, reasoning, tokens, stats). The streaming endpoint
  serialises it, the non-streaming endpoint and the CLI fold it into one answer, so
  there is a single code path to test.
- **The map is honest about what it is.** It is the two principal components of the
  stored embeddings, computed with numpy and cached alongside the matrix; the
  question is projected with the same transform. It shows neighbourhoods only, and
  the page says so. Ranking never uses the 2D positions.
- **Model backends sit behind a small protocol** (`ChatBackend`: structured output,
  streamed events, whether the model can reason), with Ollama and OpenAI-compatible
  implementations. Whether a model is hosted is derived from its configuration, so
  the warning that excerpts leave the machine cannot be forgotten for a new entry.
- **Re-ingesting is cheap.** Files are fingerprinted, unchanged ones are skipped, and
  the index refuses to mix vectors from two embedding models.
- **No front-end build.** The page is one static HTML file with no dependencies. All
  model and document text is inserted with `textContent`, never as HTML. The folder
  colors were checked for colorblind separation in both themes.
- **Tests run without a model.** The 100 tests use fake embedding and chat backends
  and an in-process HTTP transport, so CI needs no Ollama and finishes in seconds.

## Limits

- Scanned PDFs have no text layer and are rejected; run OCR on them first.
- The API has no authentication and binds to `127.0.0.1`. Do not expose it on a
  network as it is: `/documents/url` makes the server fetch any URL it is given.
- Search is a brute-force scan held in memory, which suits a personal collection
  (hundreds of thousands of chunks), not millions. Past that it needs an approximate
  index.
- Retrieval is embedding similarity only: no keyword search and no reranking, so an
  exact phrase or an ID can be missed where a hybrid search would find it.
- Chunks are sized in characters and split on paragraphs. Tables and other layout in
  PDFs are flattened to text.
- There is no evaluation set. Answer quality has been checked by hand, not measured.
- It is built for one person on one machine: no accounts, no per-user libraries.
- Uploads are identified by file name, folder ingests by absolute path.

## Development

```bash
.venv/bin/pytest
.venv/bin/ruff check .
```

Tests use a fake model backend and do not need Ollama.

## License

[MIT](LICENSE)
