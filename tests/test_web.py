import pytest
from fastapi.testclient import TestClient

from citewell.answer import Quote
from citewell.search import Hit
from citewell.web import create_app, highlight


def test_highlight_marks_the_quotes_and_escapes_everything():
    hit = Hit("d:0", "d", "T", "", "", None, "a <b> c. Second & last.", 0)
    html = highlight(hit, [Quote("Second & last.", "d:0", 1, 9, 23), Quote("other", "d:1", 2, 0, 5)])
    assert html == "a &lt;b&gt; c. <mark>Second &amp; last.</mark>"


@pytest.fixture(scope="module")
def client(settings, embedder):
    with TestClient(create_app(settings, embedder)) as client:
        yield client


@pytest.mark.integration
class TestWithDatabase:
    def test_page_shows_the_answer_with_the_marked_passage(self, client):
        page = client.get("/", params={"q": "How long is the Daily Scrum?"})
        assert page.status_code == 200
        assert "<mark>The Daily Scrum is a 15-minute event" in page.text
        assert "page 10" in page.text

    def test_page_without_a_question_is_just_the_form(self, client):
        page = client.get("/")
        assert page.status_code == 200 and "<form" in page.text and "Passages" not in page.text

    def test_page_says_not_found(self, client):
        page = client.get("/", params={"q": "How does Kafka order messages?"})
        assert "Not found in the documents." in page.text and "<mark>" not in page.text

    def test_html_in_questions_and_documents_is_shown_as_text(self, client):
        page = client.get("/", params={"q": '"><script>alert(2)</script> rye bread label'})
        assert "<script>" not in page.text

    def test_api_answer(self, client):
        body = client.get("/api/ask", params={"q": "How long is the Daily Scrum?"}).json()
        assert body["found"] is True
        assert body["quotes"][0]["passage_id"] == body["passages"][body["quotes"][0]["number"] - 1]["id"]

    @pytest.mark.parametrize("params", [{}, {"q": ""}, {"q": "x" * 501}, {"q": "x", "mode": "magic"}])
    def test_api_refuses_bad_input(self, client, params):
        assert client.get("/api/ask", params=params).status_code == 422

    def test_api_passage_and_health(self, client):
        passage = client.get("/api/passages/twelve-factor/config:0")
        assert passage.status_code == 200 and passage.json()["document_id"] == "twelve-factor/config"
        assert client.get("/api/passages/nothing:0").status_code == 404
        assert client.get("/healthz").json()["passages"] > 0
