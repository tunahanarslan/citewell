"""Read a folder of documents into PostgreSQL. Running it twice changes nothing the second time."""

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

import psycopg

from citewell.chunk import MAX_WORDS, Passage, make_passages
from citewell.embed import MODEL_ID, Embedder
from citewell.parse import SUPPORTED, parse_file

# Raise this number when parsing or splitting changes, so that every document is read again.
SPLIT_VERSION = 2


@dataclass(frozen=True)
class Report:
    added: int
    unchanged: int
    removed: int
    passages: int


def ingest(connection: psycopg.Connection, embedder: Embedder, folder: Path) -> Report:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not files:
        raise ValueError(f"no Markdown, HTML or PDF files in {folder}")
    details = _read_sources(folder)
    known = dict(connection.execute("SELECT id, fingerprint FROM document").fetchall())

    added = unchanged = 0
    seen: set[str] = set()
    for path in files:
        relative = path.relative_to(folder)
        document_id = relative.with_suffix("").as_posix()
        if document_id in seen:
            raise ValueError(f"two files share the id {document_id}")
        seen.add(document_id)
        mark = _fingerprint(path, details.get(relative.as_posix(), {}))
        if known.get(document_id) == mark:
            unchanged += 1
            continue
        _store(connection, embedder, path, document_id, details.get(relative.as_posix(), {}), mark)
        added += 1

    gone = sorted(set(known) - seen)
    connection.execute("DELETE FROM document WHERE id = ANY(%s)", (gone,))
    total = connection.execute("SELECT count(*) FROM passage").fetchone()[0]
    return Report(added, unchanged, len(gone), total)


def _store(connection, embedder: Embedder, path: Path, document_id: str, info: dict, mark: str) -> None:
    passages = make_passages(parse_file(path))
    title = info.get("title") or path.stem
    vectors = embedder.embed([_text_to_embed(title, p) for p in passages])
    # One transaction per document: readers see the old version or the new one, never half of it.
    with connection.transaction():
        connection.execute("DELETE FROM document WHERE id = %s", (document_id,))
        connection.execute(
            "INSERT INTO document (id, title, format, source_url, licence, fingerprint)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            (
                document_id,
                title,
                SUPPORTED[path.suffix.lower()],
                info.get("url", ""),
                info.get("licence", ""),
                mark,
            ),
        )
        with connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO passage (id, document_id, position, heading, page, body, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (f"{document_id}:{i}", document_id, i, p.heading, p.page, p.text, vector)
                    for i, (p, vector) in enumerate(zip(passages, vectors, strict=True))
                ],
            )


def _text_to_embed(title: str, passage: Passage) -> str:
    # The heading says what a short passage is about, so it is embedded together with the text.
    return f"{title}. {passage.heading}\n{passage.text}"


def _fingerprint(path: Path, info: dict) -> str:
    recipe = f"{MODEL_ID}|{MAX_WORDS}|{SPLIT_VERSION}|{sorted(info.items())}"
    return hashlib.sha256(path.read_bytes() + recipe.encode()).hexdigest()


def _read_sources(folder: Path) -> dict[str, dict]:
    """Titles, links and licences from sources.toml. A folder without that file works too."""
    manifest = folder / "sources.toml"
    if not manifest.exists():
        return {}
    entries = tomllib.loads(manifest.read_text(encoding="utf-8")).get("document", [])
    return {entry["file"]: entry for entry in entries}
