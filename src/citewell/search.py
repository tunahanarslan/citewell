"""Three ways to find passages: by meaning (vector), by words (text), and both together (hybrid)."""

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from psycopg import Connection
from psycopg.rows import class_row

Mode = Literal["vector", "text", "hybrid"]
MODES: tuple[Mode, ...] = get_args(Mode)

# How many passages each search hands to the merge step.
CANDIDATES = 20
# The constant from the paper that introduced reciprocal rank fusion (Cormack et al., 2009).
RRF_K = 60


@dataclass(frozen=True)
class Hit:
    """A passage and its score. The scale of the score depends on the search mode."""

    id: str
    document_id: str
    title: str
    source_url: str
    heading: str
    page: int | None
    body: str
    score: float


_COLUMNS = "p.id, p.document_id, d.title, d.source_url, p.heading, p.page, p.body"

_VECTOR_SQL = f"""
    SELECT {_COLUMNS}, 1 - (p.embedding <=> %(vector)s) AS score
    FROM passage p JOIN document d ON d.id = p.document_id
    ORDER BY p.embedding <=> %(vector)s, p.id
    LIMIT %(limit)s
"""

# plainto_tsquery joins the words with AND, so one unusual word in a long question means no result.
# Swapping & for | keeps passages that match only some of the words. The rank puts better ones first.
# ts_rank was clearly better than ts_rank_cd here: ts_rank_cd looks at how close the words are to each
# other, which says little when most of the words of a question are allowed to be missing.
_TEXT_SQL = f"""
    WITH q AS (
        SELECT replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery AS query
    )
    SELECT {_COLUMNS}, ts_rank(p.search, q.query) AS score
    FROM q, passage p JOIN document d ON d.id = p.document_id
    WHERE p.search @@ q.query
    ORDER BY score DESC, p.id
    LIMIT %(limit)s
"""


def search(
    connection: Connection, question: str, vector: np.ndarray, mode: Mode = "hybrid", limit: int = 5
) -> list[Hit]:
    if mode == "vector":
        return by_vector(connection, vector, limit)
    if mode == "text":
        return by_text(connection, question, limit)
    if mode == "hybrid":
        lists = [by_vector(connection, vector, CANDIDATES), by_text(connection, question, CANDIDATES)]
        return merge(lists)[:limit]
    raise ValueError(f"unknown search mode: {mode}")


def by_vector(connection: Connection, vector: np.ndarray, limit: int) -> list[Hit]:
    with connection.cursor(row_factory=class_row(Hit)) as cursor:
        return cursor.execute(_VECTOR_SQL, {"vector": vector, "limit": limit}).fetchall()


def by_text(connection: Connection, question: str, limit: int) -> list[Hit]:
    with connection.cursor(row_factory=class_row(Hit)) as cursor:
        return cursor.execute(_TEXT_SQL, {"question": question, "limit": limit}).fetchall()


def merge(lists: list[list[Hit]]) -> list[Hit]:
    """Reciprocal rank fusion.

    A cosine similarity and a text rank are on different scales, so they cannot be added.
    Positions can: each list gives a passage 1 / (60 + position), and the points are summed.
    A passage that is near the top of both lists wins.
    """
    points: dict[str, float] = {}
    hits: dict[str, Hit] = {}
    for ranked in lists:
        for position, hit in enumerate(ranked, start=1):
            points[hit.id] = points.get(hit.id, 0.0) + 1 / (RRF_K + position)
            hits.setdefault(hit.id, hit)
    order = sorted(points, key=lambda passage_id: (-points[passage_id], passage_id))
    return [Hit(**{**vars(hits[i]), "score": points[i]}) for i in order]


def get_passage(connection: Connection, passage_id: str) -> Hit | None:
    with connection.cursor(row_factory=class_row(Hit)) as cursor:
        return cursor.execute(
            f"SELECT {_COLUMNS}, 0::float8 AS score"
            " FROM passage p JOIN document d ON d.id = p.document_id WHERE p.id = %s",
            (passage_id,),
        ).fetchone()
