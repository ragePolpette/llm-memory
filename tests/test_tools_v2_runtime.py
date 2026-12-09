"""Behaviour of the v2 tool layer at run time: logging, error mapping, concurrency."""

from __future__ import annotations

import asyncio
import json
import logging
import time

import pytest
import structlog
from mcp import types
from mcp.server import Server
from structlog.testing import capture_logs

from src.config import get_config
from src.logging_setup import configure_logging
from src.mcp_server import tools_v2
from src.store_v2.retrieval import HybridRetriever
from src.store_v2.service import MemoryServiceV2
from src.store_v2.store import MemoryStore


@pytest.fixture
def service(tmp_path):
    store = MemoryStore(tmp_path / "m.db", use_sqlite_vec=False)
    store.ensure_project("prj")
    yield MemoryServiceV2(store, HybridRetriever(store))
    store.close()


def test_every_call_logs_one_event_without_content(service):
    with capture_logs() as logs:
        tools_v2.call(service, "memory.note", {"project_id": "prj", "content": "segreto di stato", "agent_id": "a1"})
        tools_v2.call(service, "memory.recall", {"project_id": "prj", "query": "stato", "agent_id": "a1"})
        tools_v2.call(service, "memory.save", {"project_id": "prj", "type": "decision", "statement": "x"})
        tools_v2.call(service, "memory.nope", {})
    events = [entry for entry in logs if entry["event"] == "memory.tool"]
    assert [e["tool"] for e in events] == ["memory.note", "memory.recall", "memory.save", "memory.nope"]
    note, recall, save, unknown = events
    assert note["ok"] is True and note["agent"] == "a1" and note["project_id"] == "prj" and note["seen_before"] == 0
    assert recall["items"] == 1 and recall["mode"] == "text" and recall["degraded"] is True
    assert save["ok"] is False and save["error_code"] == "invalid_argument" and save["log_level"] == "warning"
    assert unknown["error_code"] == "unknown_tool"
    assert "stato" not in json.dumps(logs, default=str)  # neither the content nor the query


def test_signature_errors_are_invalid_arguments_but_bugs_are_not(service, monkeypatch):
    result = tools_v2.call(service, "memory.note", {"project_id": "prj"})
    assert result.isError and result.structuredContent["error"]["code"] == "invalid_argument"

    def broken(caller, **kwargs):
        raise TypeError("unsupported operand type(s) for +: 'int' and 'str'")

    monkeypatch.setattr(service, "note", broken)
    with pytest.raises(TypeError, match="unsupported operand"):
        tools_v2.call(service, "memory.note", {"project_id": "prj", "content": "x"})


async def test_a_slow_call_does_not_block_the_event_loop(service, monkeypatch):
    def slow_recall(caller, **kwargs):
        time.sleep(0.5)  # e.g. waiting for the embedding provider
        return {"items": []}

    monkeypatch.setattr(service, "recall", slow_recall)
    server = Server("test")
    tools_v2.register_tools_v2(server, service)
    handler = server.request_handlers[types.CallToolRequest]
    request = types.CallToolRequest(method="tools/call", params=types.CallToolRequestParams(
        name="memory.recall", arguments={"project_id": "prj", "query": "x"}))

    ticks = 0

    async def ticker():
        nonlocal ticks
        for _ in range(8):
            await asyncio.sleep(0.03)
            ticks += 1

    result, _ = await asyncio.gather(handler(request), ticker())
    assert ticks == 8 and not result.root.isError


def test_json_log_format(capsys):
    try:
        configure_logging(fmt="json")
        structlog.get_logger("t").info("memory.tool", tool="memory.get", ok=True)
        logging.getLogger("src.store_v2.indexer").warning("embedding pass stopped: %s", "HTTP 503")
        lines = [json.loads(line) for line in capsys.readouterr().err.strip().splitlines()]
        assert lines[0]["event"] == "memory.tool" and lines[0]["tool"] == "memory.get" and lines[0]["level"] == "info"
        assert lines[1]["event"] == "log" and lines[1]["level"] == "warning"
        assert lines[1]["message"] == "embedding pass stopped: HTTP 503"
        assert lines[1]["logger"] == "src.store_v2.indexer"
    finally:
        configure_logging(fmt="console")


def test_v2_servers_do_not_create_v1_directories(tmp_path, monkeypatch):
    for name, sub in (("MEMORY_IMPORT_EXPORT_BASE_DIR", "exchange"), ("MCP_MODELS_DIR", "models"),
                      ("HF_HOME", "hf"), ("MEMORY_SQLITE_PATH", "v1/memory.db")):
        monkeypatch.setenv(name, str(tmp_path / sub))
    get_config(create_dirs=False)
    assert list(tmp_path.iterdir()) == []
