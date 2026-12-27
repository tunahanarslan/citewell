import hashlib
import tomllib

import pytest
from conftest import DOCUMENTS, QUESTIONS

from citewell.chunk import make_passages
from citewell.evaluate import Result, _plain, contains_evidence, load_questions
from citewell.parse import SUPPORTED, parse_file


def test_metrics_on_a_small_example():
    result = Result("hybrid", ranks=[1, 4, 6, None])
    assert result.recall_at_5 == 0.5
    assert result.reciprocal_rank == pytest.approx((1 + 1 / 4 + 1 / 6) / 4)


def test_evidence_ignores_case_line_breaks_and_curly_quotes():
    assert contains_evidence("It’s a\n15-minute  Event.", ("it's a 15-minute event",))
    assert not contains_evidence("It is a meeting.", ("it's a 15-minute event",))


def test_the_question_set_is_big_enough_and_the_splits_do_not_overlap():
    dev, test = load_questions(QUESTIONS, "dev"), load_questions(QUESTIONS, "test")
    assert len(test) >= 40
    assert sum(not question.evidence for question in test) >= 8
    assert not {q.text for q in dev} & {q.text for q in test}


def test_every_quote_points_at_one_place_in_the_documents():
    files = [path for path in DOCUMENTS.rglob("*") if path.suffix in SUPPORTED]
    bodies = [_plain(passage.text) for path in files for passage in make_passages(parse_file(path))]
    for question in load_questions(QUESTIONS, "dev") + load_questions(QUESTIONS, "test"):
        for quote in question.evidence:
            found = sum(_plain(quote) in body for body in bodies)
            assert found == 1, f"{quote!r} is in {found} passages"


def test_documents_are_unchanged_copies_with_a_source_and_a_licence():
    entries = tomllib.loads((DOCUMENTS / "sources.toml").read_text(encoding="utf-8"))["document"]
    files = {
        path.relative_to(DOCUMENTS).as_posix() for path in DOCUMENTS.rglob("*") if path.suffix in SUPPORTED
    }
    assert {entry["file"] for entry in entries} == files
    for entry in entries:
        assert entry["licence"] and entry["copied_from"].startswith("https://")
        assert hashlib.sha256((DOCUMENTS / entry["file"]).read_bytes()).hexdigest() == entry["sha256"], entry[
            "file"
        ]
