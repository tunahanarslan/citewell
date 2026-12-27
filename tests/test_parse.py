from pathlib import Path

import pytest
from pypdf import PdfWriter

from citewell.parse import Block, parse_file, parse_html, parse_markdown

DOCUMENTS = Path(__file__).parent.parent / "data" / "documents"


def test_markdown_blocks_know_the_headings_above_them():
    blocks = parse_markdown("# A\n\nfirst\n\n## B\n\nsecond\n\n### C\n\nthird\n\n## D\n\nfourth\n")
    assert blocks == [
        Block("first", ("A",)),
        Block("second", ("A", "B")),
        Block("third", ("A", "B", "C")),
        Block("fourth", ("A", "D")),
    ]


def test_markdown_lists_tables_and_code_are_kept():
    source = "- one\n  - inner\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```\nx = 1\n\ny = 2\n```\n"
    assert [block.text for block in parse_markdown(source)] == [
        "one",
        "inner",
        "two",
        "a | b",
        "1 | 2",
        "x = 1\n\ny = 2",
    ]


def test_inline_markup_does_not_split_a_sentence():
    blocks = parse_markdown("Use **strict** `config`\nin the [environment](https://example.org).")
    assert blocks == [Block("Use strict config in the environment.")]


def test_html_skips_everything_around_the_content():
    text = " ".join(
        b.text for b in parse_html((Path(__file__).parent / "fixtures" / "notes.html").read_text())
    )
    assert "sourdough starter" in text
    for noise in ("secret", "Home", "Contact"):
        assert noise not in text


def test_a_definition_stays_with_its_term():
    blocks = parse_html("<dl><dt>shadow</dt><dd><p>To prefer another package.</p><p>More.</p></dd></dl>")
    assert [block.text for block in blocks] == ["shadow: To prefer another package.", "More."]


def test_pdf_has_page_numbers_and_headings_from_font_sizes():
    blocks = parse_file(DOCUMENTS / "scrum" / "2020-Scrum-Guide-US.pdf")
    daily = next(block for block in blocks if "15-minute event" in block.text)
    assert daily.page == 10
    assert daily.headings[-2:] == ("Scrum Events", "Daily Scrum")
    assert not any("......" in block.text for block in blocks), "the table of contents is not content"


def test_a_scanned_pdf_without_text_is_refused(tmp_path):
    scan = tmp_path / "scan.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    writer.write(scan)
    with pytest.raises(ValueError, match="no text layer"):
        parse_file(scan)


def test_unknown_file_types_are_refused():
    with pytest.raises(ValueError, match="unsupported"):
        parse_file(Path("notes.docx"))
