"""The MCP server, used the way an AI assistant uses it: through the client of the official SDK."""

import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from mcp import Client, StdioServerParameters

from citewell.web import create_app

pytestmark = [pytest.mark.integration, pytest.mark.anyio]


@pytest.fixture(scope="module")
def http_url(settings, embedder):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(settings, embedder), port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(params=["http", "stdio"])
def target(request, settings, http_url):
    if request.param == "http":
        return http_url
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "citewell.cli", "mcp"],
        env={
            "CITEWELL_DATABASE_URL": settings.database_url,
            "CITEWELL_MODEL_DIR": str(Path(settings.model_dir).resolve()),
        },
    )


async def test_a_real_client_session(target):
    async with Client(target) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(tools) == {"search_passages", "get_passage", "list_documents"}
        assert all(tool.annotations.read_only_hint for tool in tools.values())

        found = await client.call_tool(
            "search_passages", {"query": "How long is the Daily Scrum?", "limit": 3}
        )
        assert not found.is_error
        assert found.structured_content["found"] is True
        passages = found.structured_content["passages"]
        assert len(passages) == 3
        best = next(p for p in passages if "15-minute event" in p["text"])
        assert best["page"] == 10

        single = await client.call_tool("get_passage", {"passage_id": best["id"]})
        assert single.structured_content == best

        nothing = await client.call_tool("search_passages", {"query": "How does Kafka order messages?"})
        assert nothing.structured_content["found"] is False
        assert nothing.structured_content["passages"] == []
        assert "Not found in the documents." in nothing.structured_content["message"]

        documents = (await client.call_tool("list_documents", {})).structured_content["result"]
        assert {"scrum/2020-Scrum-Guide-US", "notes"} <= {document["id"] for document in documents}

        wrong_id = await client.call_tool("get_passage", {"passage_id": "nothing:0"})
        assert wrong_id.is_error and "no passage with the id" in wrong_id.content[0].text
        too_many = await client.call_tool("search_passages", {"query": "Sprint", "limit": 1000})
        assert too_many.is_error
