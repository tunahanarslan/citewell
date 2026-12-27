import pytest

from citewell.search import Hit, merge


def hit(name: str, score: float = 0.0) -> Hit:
    return Hit(name, "doc", "Title", "", "", None, "body", score)


def test_a_passage_in_both_lists_beats_the_top_of_one_list():
    merged = merge([[hit("a"), hit("b")], [hit("c"), hit("b")]])
    assert [h.id for h in merged] == ["b", "a", "c"]
    assert merged[0].score == pytest.approx(2 / 62)


def test_the_original_scores_do_not_matter():
    small = merge([[hit("a", 0.9), hit("b", 0.1)], [hit("b", 0.001)]])
    large = merge([[hit("a", 900), hit("b", 100)], [hit("b", 5)]])
    assert small == large


def test_one_empty_list_keeps_the_order_of_the_other():
    assert [h.id for h in merge([[hit("a"), hit("b")], []])] == ["a", "b"]
