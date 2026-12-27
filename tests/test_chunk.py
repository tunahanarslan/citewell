from citewell.chunk import make_passages, sentence_spans
from citewell.parse import Block


def sentences(text: str) -> list[str]:
    return [text[start:end] for start, end in sentence_spans(text)]


def test_blocks_under_one_heading_are_joined():
    passages = make_passages([Block("one", ("A",)), Block("two", ("A",))])
    assert [(p.heading, p.text) for p in passages] == [("A", "one\ntwo")]


def test_a_passage_never_crosses_a_heading_or_a_page():
    blocks = [Block("one", ("A",), 1), Block("two", ("B",), 1), Block("three", ("B",), 2)]
    assert [(p.heading, p.page, p.text) for p in make_passages(blocks)] == [
        ("A", 1, "one"),
        ("B", 1, "two"),
        ("B", 2, "three"),
    ]


def test_a_long_block_is_split_between_sentences():
    text = " ".join(f"Sentence number {n} has six words." for n in range(20))
    passages = make_passages([Block(text)], max_words=30)
    assert all(len(p.text.split()) <= 30 and p.text.endswith(".") for p in passages)
    assert " ".join(p.text for p in passages) == text, "nothing may get lost"


def test_sentences_end_at_punctuation_and_line_ends():
    text = "First one. Second one! Is this third?\nfourth without a dot"
    assert sentences(text) == ["First one.", "Second one!", "Is this third?", "fourth without a dot"]


def test_abbreviations_and_version_numbers_do_not_end_a_sentence():
    assert sentences("Use a tool, e.g. Docker or i.e. Podman. Version 1.0.0 is out.") == [
        "Use a tool, e.g. Docker or i.e. Podman.",
        "Version 1.0.0 is out.",
    ]


def test_a_closing_quote_belongs_to_its_sentence():
    assert sentences('He said "stop." Then he left.') == ['He said "stop."', "Then he left."]
