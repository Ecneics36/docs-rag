# Security

## Reporting a problem

Please report security problems privately, not in a public issue: on this repository's
**Security** tab choose **Report a vulnerability**. I aim to reply within a week.

## What to know before running it

docs-rag is built to run on your own machine for one person.

- The server binds to `127.0.0.1` and has no authentication. Do not expose it to a
  network as it is.
- `POST /documents/url` makes the server fetch whatever URL it is given. On a shared
  host that would let a caller reach internal addresses, so it would need an
  allow-list or a block on private addresses first.
- The index (`data/`) holds the text of your documents, and `.env` holds any API keys.
  Both are ignored by git; keep them out of commits.
- A hosted chat model receives your question and the retrieved excerpts. The shipped
  configuration is local-only, and the app labels hosted models before you ask.
