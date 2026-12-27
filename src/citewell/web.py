"""One page, a small JSON API and the MCP endpoint, all on the same search."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape

from citewell.answer import NOT_FOUND, Answer, Quote, answer
from citewell.db import read_only_pool
from citewell.embed import Embedder
from citewell.mcp_server import build_mcp_server
from citewell.search import Hit, Mode, get_passage
from citewell.settings import Settings

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

QuestionText = Annotated[str, Query(min_length=1, max_length=500)]


def create_app(settings: Settings, embedder: Embedder | None = None) -> FastAPI:
    pool = read_only_pool(settings.database_url)
    model = embedder or Embedder(settings.model_dir)
    mcp_server = build_mcp_server(pool.connection, lambda: model)
    mcp_app = mcp_server.streamable_http_app()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        pool.open(wait=True, timeout=30)
        # A mounted app does not run its own lifespan, so the MCP sessions are started here.
        async with mcp_server.session_manager.run():
            yield
        pool.close()

    app = FastAPI(title="citewell", lifespan=lifespan)

    # Plain "def" routes on purpose: the model and the database driver block, and FastAPI
    # runs such routes in a thread so one slow question does not stop the others.
    @app.get("/", response_class=HTMLResponse)
    def page(request: Request, q: Annotated[str, Query(max_length=500)] = "", mode: Mode = "hybrid"):
        result = None
        if q.strip():
            with pool.connection() as connection:
                result = answer(connection, model, q.strip(), mode)
        context = {"q": q, "mode": mode, "result": result, "not_found": NOT_FOUND, "highlight": highlight}
        return templates.TemplateResponse(request, "index.html", context)

    @app.get("/api/ask")
    def ask(q: QuestionText, mode: Mode = "hybrid") -> Answer:
        with pool.connection() as connection:
            return answer(connection, model, q, mode)

    @app.get("/api/passages/{passage_id:path}")
    def passage(passage_id: str) -> Hit:
        with pool.connection() as connection:
            hit = get_passage(connection, passage_id)
        if hit is None:
            raise HTTPException(404, "There is no passage with this id.")
        return hit

    @app.get("/healthz")
    def health() -> dict[str, int]:
        with pool.connection() as connection:
            return {"passages": connection.execute("SELECT count(*) FROM passage").fetchone()[0]}

    app.mount("/", mcp_app)  # serves /mcp; must come last because it matches every path
    return app


def highlight(hit: Hit, quotes: list[Quote]) -> Markup:
    """The passage as safe HTML with the quoted sentences marked."""
    parts: list[Markup] = []
    position = 0
    for quote in sorted((q for q in quotes if q.passage_id == hit.id), key=lambda q: q.start):
        parts.append(escape(hit.body[position : quote.start]))
        parts.append(Markup("<mark>{}</mark>").format(hit.body[quote.start : quote.end]))
        position = quote.end
    parts.append(escape(hit.body[position:]))
    return Markup("").join(parts)
