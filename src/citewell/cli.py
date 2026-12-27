"""Command line: citewell ingest | ask | eval | serve | mcp"""

import argparse
import sys
from pathlib import Path

from citewell.search import MODES
from citewell.settings import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="citewell", description="Questions and answers with exact quotes.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("ingest", help="read the documents folder into the database")
    command.add_argument("folder", nargs="?", type=Path)
    command = commands.add_parser("ask", help="answer one question")
    command.add_argument("question")
    command.add_argument("--mode", choices=MODES, default="hybrid")
    command = commands.add_parser("eval", help="measure search and refusals")
    command.add_argument("--split", choices=["dev", "test"], default="test")
    command.add_argument("--questions", type=Path, default=Path("data/eval/questions.toml"))
    command.add_argument(
        "--min-recall", type=float, help="exit with an error when hybrid recall at 5 is lower"
    )
    command.add_argument("--misses", action="store_true", help="also list what hybrid search got wrong")
    command = commands.add_parser("serve", help="start the web page, the API and the MCP endpoint")
    command.add_argument("--host", default="127.0.0.1")
    command.add_argument("--port", type=int, default=8095)
    commands.add_parser("mcp", help="run the MCP server over stdin and stdout")
    commands.add_parser("download-model", help="fetch the embedding model into the cache")
    arguments = parser.parse_args(argv)
    # Windows consoles often use an old code page that cannot print every character of the documents.
    sys.stdout.reconfigure(errors="replace")
    return globals()[f"_{arguments.command.replace('-', '_')}"](arguments, Settings())


def _ingest(arguments, settings: Settings) -> int:
    from citewell.db import connect
    from citewell.embed import Embedder
    from citewell.ingest import ingest

    with connect(settings.database_url) as connection:
        done = ingest(connection, Embedder(settings.model_dir), arguments.folder or settings.documents_dir)
    print(
        f"{done.added} documents read, {done.unchanged} unchanged, {done.removed} removed."
        f" {done.passages} passages in the database."
    )
    return 0


def _ask(arguments, settings: Settings) -> int:
    from citewell.answer import NOT_FOUND, answer
    from citewell.db import read_only_pool
    from citewell.embed import Embedder

    with read_only_pool(settings.database_url) as pool, pool.connection() as connection:
        result = answer(connection, Embedder(settings.model_dir), arguments.question, arguments.mode)
    if not result.found:
        print(f"{NOT_FOUND} {result.reason}")
        return 0
    for quote in result.quotes:
        print(f"{quote.text} [{quote.number}]\n")
    for number in sorted({quote.number for quote in result.quotes}):
        hit = result.passages[number - 1]
        page = f", page {hit.page}" if hit.page else ""
        print(f"[{number}] {hit.title}{page}, {hit.heading} ({hit.id})")
    return 0


def _eval(arguments, settings: Settings) -> int:
    from citewell import evaluate
    from citewell.db import read_only_pool
    from citewell.embed import Embedder

    questions = evaluate.load_questions(arguments.questions, arguments.split)
    embedder = Embedder(settings.model_dir)
    with read_only_pool(settings.database_url) as pool, pool.connection() as connection:
        results = evaluate.run(connection, embedder, questions)
        limits = evaluate.suggest_limits(connection, embedder, questions) if arguments.split == "dev" else ""
    vector, _, hybrid = results
    answerable = sum(bool(q.evidence) for q in questions)
    print(f"{len(questions)} {arguments.split} questions: {answerable} with an answer in the documents,")
    print(f"{len(questions) - answerable} without.\n")
    print(evaluate.report(results))
    print(f"\n{evaluate.compare(vector, hybrid)}")
    if limits:
        print(limits)
    if arguments.misses:
        print(f"\nWhat hybrid search got wrong:\n{evaluate.misses(hybrid, questions)}")
    if arguments.min_recall is not None and hybrid.recall_at_5 < arguments.min_recall:
        print(f"Hybrid recall at 5 is below {arguments.min_recall:.0%}.", file=sys.stderr)
        return 1
    return 0


def _serve(arguments, settings: Settings) -> int:
    import uvicorn

    from citewell.web import create_app

    uvicorn.run(create_app(settings), host=arguments.host, port=arguments.port)
    return 0


def _mcp(_arguments, settings: Settings) -> int:
    from citewell.db import read_only_pool
    from citewell.embed import Embedder
    from citewell.mcp_server import build_mcp_server

    embedder = Embedder(settings.model_dir)
    with read_only_pool(settings.database_url) as pool:
        build_mcp_server(pool.connection, lambda: embedder).run("stdio")
    return 0


def _download_model(_arguments, settings: Settings) -> int:
    from citewell.embed import download_model

    print(download_model(settings.model_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
