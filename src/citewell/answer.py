"""Build an answer out of sentences that are really in the documents, or refuse.

There is no language model that writes text here. An answer is a short list of quotes, and
each quote knows which passage it came from and where it starts and ends.
"""

from dataclasses import dataclass

import numpy as np
from psycopg import Connection

from citewell.chunk import sentence_spans
from citewell.embed import Embedder
from citewell.search import Hit, Mode, by_vector, search

PASSAGES = 5  # passages shown next to an answer
QUOTE_FROM = 3  # only the best passages may be quoted
MAX_QUOTES = 3
QUOTE_MARGIN = 0.05  # a second or third quote must be almost as close to the question as the best one
MIN_QUOTE_WORDS = 4

# Refuse when even the closest passage is less similar to the question than this.
# The number is the one that "citewell eval --split dev" suggests. A higher limit refuses more
# questions that have no answer, but also more questions that do have one.
MIN_SIMILARITY = 0.70

NOT_FOUND = "Not found in the documents."


@dataclass(frozen=True)
class Quote:
    text: str
    passage_id: str
    number: int  # position of the passage in Answer.passages, starting at 1: the [1] on the page
    start: int
    end: int


@dataclass(frozen=True)
class Answer:
    question: str
    found: bool
    reason: str  # why there is no answer; empty when there is one
    quotes: list[Quote]
    passages: list[Hit]


def answer(connection: Connection, embedder: Embedder, question: str, mode: Mode = "hybrid") -> Answer:
    vector = embedder.embed_question(question)
    passages = search(connection, question, vector, mode, PASSAGES)
    reason = refusal_reason(connection, question, vector, mode, passages)
    if reason:
        return Answer(question, False, reason, [], passages)
    return Answer(question, True, "", pick_quotes(embedder, vector, passages), passages)


def refusal_reason(
    connection: Connection, question: str, vector: np.ndarray, mode: Mode, passages: list[Hit]
) -> str:
    """Why the documents cannot support an answer, or an empty string when they can.

    Each mode may only use its own signal: similarity for vector search, words for text search.
    """
    if not passages:
        return "No passage shares a word with the question."
    if mode != "vector" and (missing := unknown_words(connection, question)):
        words = ", ".join(f'"{word}"' for word in missing)
        return f"The documents never use the word {words}."
    if mode != "text" and best_similarity(connection, vector) < MIN_SIMILARITY:
        return "No passage is close enough in meaning to the question."
    return ""


def best_similarity(connection: Connection, vector: np.ndarray) -> float:
    closest = by_vector(connection, vector, 1)
    return closest[0].score if closest else 0.0


# ts_debug splits the question the same way the index did and keeps the original spelling.
# The filter leaves out numbers, links and whole hyphenated words (their parts are checked instead).
_UNKNOWN_SQL = """
    SELECT token
    FROM ts_debug('english', %s) WITH ORDINALITY
    CROSS JOIN LATERAL unnest(lexemes) AS lexeme
    WHERE alias IN ('asciiword', 'word', 'hword_asciipart', 'hword_part')
      AND NOT EXISTS (SELECT 1 FROM passage WHERE search @@ plainto_tsquery('simple', lexeme))
    ORDER BY ordinality
"""


def unknown_words(connection: Connection, question: str) -> list[str]:
    """Words of the question, except stop words, that appear in no passage in any form."""
    return list(dict.fromkeys(row[0] for row in connection.execute(_UNKNOWN_SQL, (question,))))


def pick_quotes(embedder: Embedder, vector: np.ndarray, passages: list[Hit]) -> list[Quote]:
    quotes = [
        Quote(passage.body[start:end], passage.id, number, start, end)
        for number, passage in enumerate(passages[:QUOTE_FROM], start=1)
        for start, end in sentence_spans(passage.body)
        if len(passage.body[start:end].split()) >= MIN_QUOTE_WORDS
    ]
    if not quotes:  # nothing but tiny fragments: quote the best passage as a whole
        best = passages[0]
        return [Quote(best.body, best.id, 1, 0, len(best.body))]
    scores = embedder.embed([quote.text for quote in quotes]) @ vector
    chosen = [i for i in np.argsort(-scores)[:MAX_QUOTES] if scores[i] >= scores.max() - QUOTE_MARGIN]
    return [quotes[i] for i in sorted(chosen)]  # back in reading order
