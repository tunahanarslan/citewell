from importlib import resources

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool


def connect(database_url: str) -> psycopg.Connection:
    """A writing connection, used only by ingest. Creates the tables when they are missing."""
    connection = psycopg.connect(database_url, autocommit=True)
    connection.execute(resources.files("citewell").joinpath("schema.sql").read_text(encoding="utf-8"))
    register_vector(connection)
    return connection


def read_only_pool(database_url: str) -> ConnectionPool:
    """Connections for the web page, the API and the MCP tools. PostgreSQL refuses writes on them."""
    return ConnectionPool(
        database_url,
        min_size=1,
        max_size=5,
        open=False,
        configure=register_vector,
        kwargs={"options": "-c default_transaction_read_only=on"},
    )
