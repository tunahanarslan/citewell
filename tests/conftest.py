import shutil
from pathlib import Path

import psycopg
import pytest
from testcontainers.community.postgres import PostgresContainer

from citewell.db import connect
from citewell.embed import Embedder
from citewell.ingest import ingest
from citewell.settings import Settings

ROOT = Path(__file__).parent.parent
DOCUMENTS = ROOT / "data" / "documents"
QUESTIONS = ROOT / "data" / "eval" / "questions.toml"
IMAGE = "pgvector/pgvector:1.0.0-pg18-trixie"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    return Embedder(Settings().model_dir)


@pytest.fixture(scope="session")
def server_url():
    """A real PostgreSQL with pgvector in a throwaway container."""
    with PostgresContainer(IMAGE, driver=None).with_kwargs(mem_limit="512m") as postgres:
        yield postgres.get_connection_url()


def new_database(server_url: str, name: str) -> str:
    with psycopg.connect(server_url, autocommit=True) as connection:
        connection.execute(f'CREATE DATABASE "{name}"')
    return server_url.rsplit("/", 1)[0] + f"/{name}"


@pytest.fixture(scope="session")
def small_folder(tmp_path_factory) -> Path:
    """One file of each format, with the real manifest."""
    folder = tmp_path_factory.mktemp("documents")
    for name in ("scrum/2020-Scrum-Guide-US.pdf", "twelve-factor/config.md", "twelve-factor/logs.md"):
        (folder / name).parent.mkdir(exist_ok=True)
        shutil.copy(DOCUMENTS / name, folder / name)
    shutil.copy(DOCUMENTS / "sources.toml", folder)
    shutil.copy(ROOT / "tests" / "fixtures" / "notes.html", folder)
    return folder


@pytest.fixture(scope="session")
def database_url(server_url: str, embedder: Embedder, small_folder: Path) -> str:
    """A database that already holds the small folder. Tests only read from it."""
    url = new_database(server_url, "shared")
    with connect(url) as connection:
        ingest(connection, embedder, small_folder)
    return url


@pytest.fixture
def connection(database_url: str):
    with connect(database_url) as connection:
        yield connection


@pytest.fixture(scope="session")
def settings(database_url: str) -> Settings:
    return Settings(database_url=database_url)
