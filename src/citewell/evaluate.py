"""Measure the search and the refusals on a fixed set of questions."""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from psycopg import Connection

from citewell.answer import PASSAGES, best_similarity, pick_quotes, refusal_reason, unknown_words
from citewell.embed import Embedder
from citewell.search import CANDIDATES, MODES, Mode, search


@dataclass(frozen=True)
class Question:
    text: str
    split: str
    evidence: tuple[str, ...]
    near: bool = False


@dataclass
class Result:
    mode: Mode
    ranks: list[int | None] = field(default_factory=list)  # answerable: position of the first right passage
    kept: list[bool] = field(default_factory=list)  # answerable: not refused
    cited: list[bool] = field(default_factory=list)  # answerable: a quote comes from a right passage
    refused_far: list[bool] = field(default_factory=list)
    refused_near: list[bool] = field(default_factory=list)

    @property
    def recall_at_5(self) -> float:
        return _share([rank is not None and rank <= 5 for rank in self.ranks])

    @property
    def reciprocal_rank(self) -> float:
        return sum(1 / rank for rank in self.ranks if rank) / len(self.ranks)

    @property
    def refused(self) -> list[bool]:
        return self.refused_far + self.refused_near


def load_questions(path: Path, split: str) -> list[Question]:
    rows = tomllib.loads(path.read_text(encoding="utf-8"))["question"]
    questions = [Question(r["text"], r["split"], tuple(r["evidence"]), r.get("near", False)) for r in rows]
    return [q for q in questions if q.split == split]


def contains_evidence(body: str, evidence: tuple[str, ...]) -> bool:
    body = _plain(body)
    return any(_plain(quote) in body for quote in evidence)


def run(connection: Connection, embedder: Embedder, questions: list[Question]) -> list[Result]:
    results = {mode: Result(mode) for mode in MODES}
    for question in questions:
        vector = embedder.embed_question(question.text)
        for mode, result in results.items():
            hits = search(connection, question.text, vector, mode, CANDIDATES)
            refused = bool(refusal_reason(connection, question.text, vector, mode, hits))
            if not question.evidence:
                (result.refused_near if question.near else result.refused_far).append(refused)
                continue
            right = [contains_evidence(hit.body, question.evidence) for hit in hits]
            result.ranks.append(right.index(True) + 1 if any(right) else None)
            result.kept.append(not refused)
            quotes = [] if refused else pick_quotes(embedder, vector, hits[:PASSAGES])
            result.cited.append(any(right[quote.number - 1] for quote in quotes))
    return list(results.values())


def report(results: list[Result]) -> str:
    """A Markdown table, so the output can be pasted into the README as it is."""
    lines = [
        "| Search | Recall at 5 | MRR | Refused, no answer exists | of these: far / near topic "
        "| Wrongly refused | Quoted a right passage |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.mode} | {_count([rank is not None and rank <= 5 for rank in r.ranks])}"
            f" | {r.reciprocal_rank:.3f} | {_count(r.refused)}"
            f" | {_fraction(r.refused_far)}, {_fraction(r.refused_near)}"
            f" | {_count([not kept for kept in r.kept])} | {_count(r.cited)} |"
        )
    return "\n".join(lines)


def misses(result: Result, questions: list[Question]) -> str:
    """The questions this search got wrong, to read them one by one."""
    answerable = [q for q in questions if q.evidence]
    unanswerable = [q for q in questions if not q.evidence and not q.near] + [q for q in questions if q.near]
    lines = []
    for question, rank, kept in zip(answerable, result.ranks, result.kept, strict=True):
        if rank is None or rank > 5:
            lines.append(f"not in the first 5 (position {rank or 'over 20'}): {question.text}")
        if not kept:
            lines.append(f"wrongly refused: {question.text}")
    for question, refused in zip(unanswerable, result.refused, strict=True):
        if not refused:
            lines.append(f"should have refused: {question.text}")
    return "\n".join(lines)


def compare(first: Result, second: Result) -> str:
    """How many questions only one of the two modes got into its first five."""
    pairs = [(bool(a and a <= 5), bool(b and b <= 5)) for a, b in zip(first.ranks, second.ranks, strict=True)]
    only_first = sum(a and not b for a, b in pairs)
    only_second = sum(b and not a for a, b in pairs)
    return (
        f"In the first 5 only with {first.mode}: {only_first} questions,"
        f" only with {second.mode}: {only_second} questions."
    )


def suggest_limits(connection: Connection, embedder: Embedder, questions: list[Question]) -> str:
    """The similarity limits that separate the given questions best. Meant for the dev questions."""
    rows = []
    for question in questions:
        vector = embedder.embed_question(question.text)
        similarity = best_similarity(connection, vector)
        rows.append((similarity, bool(unknown_words(connection, question.text)), bool(question.evidence)))
    lines = []
    for mode in ("vector", "hybrid"):

        def balance(limit: float, use_words: bool = mode == "hybrid") -> float:
            passed = [(s >= limit and not (use_words and unknown), ok) for s, unknown, ok in rows]
            kept = _share([p for p, ok in passed if ok])
            refused = _share([not p for p, ok in passed if not ok])
            return (kept + refused) / 2

        limits = [n / 100 for n in range(40, 96)]
        best = max(limits, key=balance)
        lines.append(
            f"Best similarity limit for {mode}: {best:.2f} (average of both rates {balance(best):.3f})"
        )
    return "\n".join(lines)


def _plain(text: str) -> str:
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).lower()


def _share(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def _fraction(values: list[bool]) -> str:
    return f"{sum(values)}/{len(values)}"


def _count(values: list[bool]) -> str:
    return f"{_share(values):.0%} ({_fraction(values)})"
