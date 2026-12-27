"""Pack blocks into passages, and split passages into sentences."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from citewell.parse import Block

MAX_WORDS = 180

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])|\n+")
_ABBREVIATION = re.compile(r"\b(e\.g|i\.e|etc|vs|cf|approx|No|Fig|Dr|Mr|Ms)\.$")


@dataclass(frozen=True)
class Passage:
    heading: str
    text: str
    page: int | None = None


def make_passages(blocks: Iterable[Block], max_words: int = MAX_WORDS) -> list[Passage]:
    """Join neighbouring blocks until a passage is full. A passage never crosses a heading or a page."""
    passages: list[Passage] = []
    current: list[str] = []
    place: tuple | None = None

    def flush() -> None:
        if current and place is not None:
            passages.append(Passage(" > ".join(place[0]), "\n".join(current), place[1]))
        current.clear()

    for block in blocks:
        here = (block.headings, block.page)
        if here != place:
            flush()
            place = here
        for piece in _split_long(block.text, max_words):
            if current and _words(current) + _words([piece]) > max_words:
                flush()
            current.append(piece)
    flush()
    return passages


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Start and end offsets of each sentence. Offsets let the page highlight the exact words."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        if "\n" not in match.group() and _ABBREVIATION.search(text[start : match.start()]):
            continue
        end = match.start() + len(match.group().rstrip())
        if text[start:end].strip():
            spans.append((start, end))
        start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _split_long(text: str, max_words: int) -> list[str]:
    if _words([text]) <= max_words:
        return [text]
    pieces: list[str] = []
    current: list[str] = []
    for start, end in sentence_spans(text):
        sentence = text[start:end]
        if current and _words(current) + _words([sentence]) > max_words:
            pieces.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _words(parts: list[str]) -> int:
    return sum(len(part.split()) for part in parts)
