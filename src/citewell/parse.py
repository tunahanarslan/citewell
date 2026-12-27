"""Turn Markdown, HTML and PDF files into one simple shape: a list of blocks.

A block is one paragraph, list item, table row or code sample, together with the
headings above it. PDF blocks also know their page number.
"""

import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from markdown_it import MarkdownIt
from pypdf import PdfReader

SUPPORTED = {".md": "markdown", ".html": "html", ".htm": "html", ".pdf": "pdf"}

HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
SKIP = {"script", "style", "nav", "header", "footer", "aside", "svg", "noscript", "template", "button"}
BLOCKS = {
    "address", "article", "blockquote", "body", "dd", "details", "div", "dl", "dt", "figure", "li", "main",
    "ol", "p", "pre", "section", "summary", "table", "tbody", "thead", "tr", "ul", *HEADINGS,
}  # fmt: skip


@dataclass(frozen=True)
class Block:
    text: str
    headings: tuple[str, ...] = ()
    page: int | None = None


def parse_file(path: Path) -> list[Block]:
    kind = SUPPORTED.get(path.suffix.lower())
    if kind == "markdown":
        return parse_markdown(path.read_text(encoding="utf-8"))
    if kind == "html":
        return parse_html(path.read_text(encoding="utf-8"))
    if kind == "pdf":
        return parse_pdf(path)
    raise ValueError(f"unsupported file type: {path.name}")


def parse_markdown(source: str) -> list[Block]:
    # Markdown is rendered to HTML first, so there is only one tree walker to get right.
    return parse_html(MarkdownIt("commonmark").enable("table").render(source))


def parse_html(source: str) -> list[Block]:
    soup = BeautifulSoup(source, "html.parser")
    root = soup.find("article") or soup.find("main") or soup.body or soup
    blocks: list[Block] = []
    trail = _HeadingTrail()
    _walk(root, blocks, trail)
    return blocks


class _HeadingTrail:
    """The headings that apply at the current point, for example ("Config", "Examples")."""

    def __init__(self) -> None:
        self._stack: list[tuple[int, str]] = []

    def add(self, level: int, text: str) -> None:
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, text))

    def current(self) -> tuple[str, ...]:
        return tuple(text for _, text in self._stack)


def _walk(node: Tag, blocks: list[Block], trail: _HeadingTrail) -> None:
    inline: list[str] = []
    term = ""  # the last <dt>, kept until its <dd> so a term is never separated from its definition

    def flush() -> None:
        text = _squeeze("".join(inline))
        inline.clear()
        if text:
            blocks.append(Block(text, trail.current()))

    for child in node.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            inline.append(str(child))
        elif not isinstance(child, Tag) or child.name in SKIP:
            continue
        elif child.name in HEADINGS:
            flush()
            if text := _squeeze(child.get_text()):
                trail.add(HEADINGS[child.name], text)
        elif child.name == "pre":
            flush()
            if text := child.get_text().strip("\n").rstrip():
                blocks.append(Block(text, trail.current()))
        elif child.name == "tr":
            flush()
            cells = [_squeeze(cell.get_text(" ")) for cell in child.find_all(["td", "th"])]
            if any(cells):
                blocks.append(Block(" | ".join(cells), trail.current()))
        elif child.name == "dt":
            flush()
            term = _squeeze(child.get_text())
        elif child.name == "dd" and term:
            flush()
            definition: list[Block] = []
            _walk(child, definition, trail)
            if definition:
                definition[0] = replace(definition[0], text=f"{term}: {definition[0].text}")
            blocks.extend(definition)
            term = ""
        elif child.name in BLOCKS:
            flush()
            _walk(child, blocks, trail)
        elif child.name == "br":
            inline.append(" ")
        else:
            inline.append(child.get_text())
    flush()


def parse_pdf(path: Path) -> list[Block]:
    """PDFs have no headings, only font sizes. A short line in a larger font than the body is a heading."""
    pages = [_pdf_lines(page) for page in PdfReader(path).pages]
    sizes = Counter()
    for lines in pages:
        for text, size in lines:
            sizes[size] += len(text)
    if not sizes.total():  # pages without text still give empty lines
        raise ValueError(f"no text layer in {path.name} (a scanned PDF needs OCR first)")
    body = sizes.most_common(1)[0][0]
    levels = {
        size: i + 1 for i, size in enumerate(sorted((s for s in sizes if s > body + 0.5), reverse=True))
    }

    blocks: list[Block] = []
    trail = _HeadingTrail()
    for number, lines in enumerate(pages, start=1):
        paragraph: list[str] = []

        def flush(page: int = number, buffer: list[str] = paragraph) -> None:
            if text := _squeeze(" ".join(buffer)):
                blocks.append(Block(text, trail.current(), page))
            buffer.clear()

        for text, size in lines:
            if not text or text.isdigit():  # blank line or page number
                flush()
            elif "....." in text:  # table of contents
                continue
            elif size in levels and len(text) < 120:
                flush()
                trail.add(levels[size], _squeeze(text))
            elif text[0] in "•●▪":
                flush()
                paragraph.append(text.lstrip("•●▪ "))
            else:
                paragraph.append(text)
        flush()
    return blocks


def _pdf_lines(page) -> list[tuple[str, float]]:
    lines: list[tuple[str, float]] = []
    parts: list[str] = []
    size = 0.0

    def visit(text, cm, tm, _font, font_size) -> None:
        nonlocal size
        for i, piece in enumerate(text.split("\n")):
            if i:
                lines.append((_squeeze("".join(parts)), size))
                parts.clear()
                size = 0.0
            if piece:
                parts.append(piece)
                if piece.strip():
                    size = max(size, round(font_size * abs(tm[3]) * abs(cm[3]), 1))

    page.extract_text(visitor_text=visit)
    lines.append((_squeeze("".join(parts)), size))
    return lines


def _squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("¶", " ")).strip()
