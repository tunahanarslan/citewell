"""Ingest, search and refusals against a real PostgreSQL with pgvector."""

import shutil

import psycopg
import pytest
from conftest import new_database

from citewell import ingest as ingest_module
from citewell.answer import answer, unknown_words
from citewell.db import connect, read_only_pool
from citewell.ingest import ingest
from citewell.search import MODES, get_passage, search

pytestmark = pytest.mark.integration


def test_ingest_reads_all_three_formats(connection):
    formats = dict(connection.execute("SELECT format, count(*) FROM document GROUP BY format").fetchall())
    assert formats == {"pdf": 1, "markdown": 2, "html": 1}


def test_ingest_only_touches_what_changed(server_url, embedder, small_folder, tmp_path):
    folder = tmp_path / "documents"
    shutil.copytree(small_folder, folder)
    with connect(new_database(server_url, "changes")) as connection:
        first = ingest(connection, embedder, folder)
        assert (first.added, first.unchanged, first.removed) == (4, 0, 0)
        second = ingest(connection, embedder, folder)
        assert (second.added, second.unchanged, second.passages) == (0, 4, first.passages)

        (folder / "twelve-factor" / "config.md").write_text("# Config\n\nOnly one sentence now.\n")
        (folder / "twelve-factor" / "logs.md").unlink()
        third = ingest(connection, embedder, folder)
        assert (third.added, third.unchanged, third.removed) == (1, 2, 1)
        bodies = connection.execute(
            "SELECT body FROM passage WHERE document_id LIKE 'twelve-factor/%'"
        ).fetchall()
        assert bodies == [("Only one sentence now.",)]


def test_a_failed_document_leaves_the_old_version_in_place(
    server_url, embedder, small_folder, tmp_path, monkeypatch
):
    folder = tmp_path / "documents"
    folder.mkdir()
    shutil.copy(small_folder / "notes.html", folder)
    with connect(new_database(server_url, "failure")) as connection:
        before = ingest(connection, embedder, folder).passages
        (folder / "notes.html").write_text("<p>New text</p>")

        class Broken:
            def embed(self, texts):
                return [["not", "a", "vector"]] * len(texts)

        with pytest.raises(psycopg.Error):
            ingest(connection, Broken(), folder)
        assert connection.execute("SELECT count(*) FROM passage").fetchone()[0] == before


def test_a_new_split_version_reads_everything_again(
    server_url, embedder, small_folder, tmp_path, monkeypatch
):
    folder = tmp_path / "documents"
    folder.mkdir()
    shutil.copy(small_folder / "notes.html", folder)
    with connect(new_database(server_url, "version")) as connection:
        ingest(connection, embedder, folder)
        monkeypatch.setattr(ingest_module, "SPLIT_VERSION", 999)
        assert ingest(connection, embedder, folder).added == 1


@pytest.mark.parametrize("mode", MODES)
def test_each_mode_finds_an_easy_passage(connection, embedder, mode):
    question = "How long is the Daily Scrum?"
    hits = search(connection, question, embedder.embed_question(question), mode, 5)
    assert any("15-minute event" in hit.body for hit in hits)
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


def test_vector_search_finds_a_paraphrase_that_shares_no_word(connection, embedder):
    question = "nourishing leaven"
    vector = embedder.embed_question(question)
    assert search(connection, question, vector, "text", 5) == []
    assert "sourdough starter" in search(connection, question, vector, "vector", 1)[0].body


@pytest.mark.parametrize(
    "question", ["", "   ", "the of and", "it's & | ! :* <-> ('", "a\\b \\", "100% \x07 ok"]
)
def test_strange_questions_do_not_break_the_text_query(connection, embedder, question):
    vector = embedder.embed_question(question)
    for mode in MODES:
        search(connection, question, vector, mode, 5)
    unknown_words(connection, question)


def test_answer_quotes_the_documents_word_for_word(connection, embedder):
    result = answer(connection, embedder, "How long is the Daily Scrum?")
    assert result.found and result.quotes
    for quote in result.quotes:
        passage = result.passages[quote.number - 1]
        assert passage.id == quote.passage_id
        assert passage.body[quote.start : quote.end] == quote.text
    assert any("15-minute event" in quote.text for quote in result.quotes)


def test_a_question_about_something_unknown_is_refused_with_the_word(connection, embedder):
    result = answer(connection, embedder, "How does Kafka order messages?")
    assert not result.found and result.quotes == []
    assert '"Kafka"' in result.reason


def test_a_question_far_from_every_passage_is_refused(connection, embedder):
    result = answer(connection, embedder, "What is the capital of France?", mode="vector")
    assert not result.found and "close enough" in result.reason
    assert result.passages, "the closest passages are still returned"


def test_unknown_words_uses_word_stems_and_keeps_the_spelling(connection):
    assert unknown_words(connection, "Sprints and Kubernetes, 12345 times") == ["Kubernetes"]


def test_get_passage(connection):
    assert get_passage(connection, "notes:0").heading == "Bakery notes > Sourdough"
    assert get_passage(connection, "notes:999") is None


def test_the_pool_for_readers_cannot_write(database_url):
    with (
        read_only_pool(database_url) as pool,
        pool.connection() as connection,
        pytest.raises(psycopg.errors.ReadOnlySqlTransaction),
    ):
        connection.execute("DELETE FROM document")
