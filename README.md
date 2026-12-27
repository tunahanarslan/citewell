# citewell

[![ci](https://github.com/tunahanarslan/citewell/actions/workflows/ci.yml/badge.svg)](https://github.com/tunahanarslan/citewell/actions/workflows/ci.yml)

Ask a question about a set of documents. citewell answers with exact quotes, shows the passages they come from,
and says "Not found in the documents" when it has no support.

It is a personal demo project. It runs on one computer, needs no API key and sends nothing to an outside service.

![A question, the quoted answer and the passage with the quote marked](docs/img/answer.png)

## Run it

You need Docker.

```
docker compose up -d --build --wait
```

Then open http://127.0.0.1:8095. The first start reads the 26 example documents into the database.
Later starts skip the documents that did not change.

Good questions to try:

- `Which cookie attribute stops JavaScript from reading the session cookie?`
- `How long may the Daily Scrum take?`
- `How does Kafka keep messages in order inside a partition?` (not in the documents)

Stop it with `docker compose down`. Add `-v` to delete the database too.

## How it works

```
Markdown, HTML, PDF ──► passages ──► PostgreSQL: text, full text index, pgvector embedding
                                          │
question ──► vector search (top 20) ──────┤
        └──► full text search (top 20) ───┴──► merge ──► enough support? ──► quotes and passages
                                                                  └──────► "Not found in the documents"
```

1. **Ingest.** Every file becomes a list of blocks with the headings above them. Markdown is turned into HTML first, so
   both share one parser. A PDF has no headings, so a short line in a larger font counts as one. Blocks are packed into
   passages of up to 180 words. A passage never crosses a heading or a page.
2. **Vector search.** [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT licence, 384 numbers per
   text) runs on the CPU. pgvector compares the question with every passage. There is no approximate index, because an
   exact comparison is fast enough for hundreds of passages.
3. **Text search.** PostgreSQL full text search. The words are joined with OR, because a long question rarely matches a
   passage in every word.
4. **Merge.** The two scores are on different scales, so only the positions count. Each list gives a passage
   1 / (60 + position) points and the points are added. This is called reciprocal rank fusion.
5. **Refuse or answer.** citewell refuses when the question uses a word that no document contains, or when the closest
   passage has a cosine similarity below 0.70. Otherwise it picks up to three sentences that are closest to the
   question and quotes them word for word.

There is no language model that writes text. The answer can sound abrupt, but every word of it is in the documents.

## Results

60 questions that were not used while building: 40 have an answer in the documents, 20 do not.

| Search | Recall at 5 | MRR | Refused, no answer exists | of these: far / near topic | Wrongly refused | Quoted a right passage |
|---|---|---|---|---|---|---|
| vector | 85% (34/40) | 0.710 | 90% (18/20) | 12/12, 6/8 | 15% (6/40) | 70% (28/40) |
| text | 80% (32/40) | 0.711 | 45% (9/20) | 9/12, 0/8 | 12% (5/40) | 62% (25/40) |
| hybrid | 80% (32/40) | 0.750 | 90% (18/20) | 12/12, 6/8 | 20% (8/40) | 68% (27/40) |

```
docker compose run --rm app eval --split test
```

What the columns mean:

- **Recall at 5**: a passage that answers the question is among the first five.
- **MRR** (mean reciprocal rank): 1 when the right passage comes first, 1/2 when it comes second, and so on.
- **Near topic**: harder questions without an answer. All their words occur in the documents, for example
  "How many parameters may a Python function have?".
- **Wrongly refused**: the documents have the answer, but citewell said no.

What I read from it:

- **Hybrid is not a clear winner.** It puts the right passage higher on average, but vector search alone finds three
  questions that hybrid misses in its first five, and hybrid finds one that vector misses. With 40 questions, one
  question is 2.5 points, so these gaps are small.
- Hybrid looked better on the 36 development questions (83% against 71%). That is why the held out part exists.
- **One in five answerable questions is refused.** The limit of 0.70 came from the development questions. A lower limit
  answers more of them, but it also accepts more questions that have no answer.

The questions are in [data/eval/questions.toml](data/eval/questions.toml). Each has quotes from the passages that
answer it, so the check does not depend on passage numbers. The refusal limit and the text ranking were chosen with
`--split dev` only. The questions were written with the documents open, so real users would ask differently. A passage
that answers a question but was not listed counts as wrong.

## Where it fails

`citewell eval --split test --misses` lists every wrong case. The main kinds:

- **Other words for the same thing.** "May I fix a bug by editing the code directly on the live server?" is answered in
  the Twelve-Factor text as "make changes to the code at runtime". Neither search connects the two.
- **A true quote can mislead.** Ask "Can we develop on SQLite and run PostgreSQL in production?" and it quotes "For
  example, using SQLite locally and PostgreSQL in production". The advice against doing that comes one
  sentence later, but the text was split there, so it is in the next passage.
- **Near topics.** "Which Python version should I use for a new project?" gets quotes about version numbers, although
  the documents do not answer it.
- The word check gets weaker as the collection grows, because more words occur somewhere. A typing mistake also leads
  to a refusal, but the message names the word.
- English only. A scanned PDF without a text layer stops the ingest with an error that names the file.

## Use it from an AI assistant (MCP)

The same search is available as three read only tools through the [Model Context
Protocol](https://modelcontextprotocol.io), built with the official Python SDK:

| Tool | What it does |
|---|---|
| `search_passages` | best passages for a question, or `found: false` |
| `get_passage` | one passage by its id |
| `list_documents` | titles, sources and licences |

With compose running, the endpoint is `http://127.0.0.1:8095/mcp` (Streamable HTTP). For a client that starts a program
instead, the command is `uv run citewell mcp`. The tools use database connections on which PostgreSQL refuses writes.

The tests open real client sessions over both transports. I have not connected it to a desktop assistant yet.
There is no login, so the port is only open to your own computer.

## Develop

You need [uv](https://docs.astral.sh/uv/), Python 3.13 and Docker.

```
uv sync
docker compose up -d --wait db
uv run citewell ingest
uv run citewell ask "How long may the Daily Scrum take?"
uv run citewell serve
uv run pytest
```

There are 55 tests. 23 need nothing but Python: `uv run pytest -m "not integration"`. The other 32 start a throwaway
PostgreSQL with pgvector through Testcontainers and cover ingest, search, refusals, the web page and the MCP sessions.
CI runs all of them, then starts the compose setup and repeats the evaluation above.

To use your own documents, run `uv run citewell ingest path/to/folder`. The database then holds that folder instead.

## Documents and licences

The code is under the [MIT licence](LICENSE). The documents in `data/documents` are unchanged copies and keep their own
licences. [sources.toml](data/documents/sources.toml) has the exact source and a checksum for each file.

| Documents | By | Licence |
|---|---|---|
| [The Twelve-Factor App](https://12factor.net), 13 pages, Markdown | Adam Wiggins and contributors | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [OWASP Cheat Sheet Series](https://cheatsheetseries.owasp.org), 7 sheets, Markdown | OWASP Cheat Sheets Series Team | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [Semantic Versioning 2.0.0](https://semver.org), Markdown | Tom Preston-Werner | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| [PEP 8, 257, 440 and 668](https://peps.python.org), HTML | their authors | public domain (PEP 668: or CC0 1.0) |
| [The Scrum Guide 2020](https://scrumguides.org), PDF | Ken Schwaber and Jeff Sutherland | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

None of these authors endorse this project.

## Made with

Python 3.13, FastAPI, PostgreSQL 18 with pgvector 1.0, fastembed (ONNX), the MCP Python SDK 2, Docker Compose, pytest,
Testcontainers and GitHub Actions. I built it with an AI coding assistant (Claude Code).
