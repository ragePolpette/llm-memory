"""The digest (what exists, one line each) and the stateless /api/tool route that hooks call."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

import src.mcp_server.http_server as http_server
from src.store_v2.digest import TITLE_CHARS, derive_title
from src.store_v2.retrieval import HybridRetriever
from src.store_v2.service import Caller, MemoryServiceV2, ServiceError
from src.store_v2.store import MemoryStore

CALLER = Caller("test-agent")
PROJECT = "prj-a"


@pytest.fixture
def store(tmp_path):
    with_store = MemoryStore(tmp_path / "memory.db", use_sqlite_vec=False)
    for project in (PROJECT, "prj-b", "__global__"):
        with_store.ensure_project(project)
    yield with_store
    with_store.close()


@pytest.fixture
def service(store):
    return MemoryServiceV2(store, HybridRetriever(store))


def save(service, statement, *, type="fact", project_id=PROJECT, **extra):
    extra.setdefault("why", "because")
    return service.save(CALLER, project_id=project_id, type=type, statement=statement, **extra)["id"]


# -- derive_title -----------------------------------------------------------------


@pytest.mark.parametrize("statement, expected", [
    ("Short rule.", "Short rule"),
    ("First clause; second clause that should not appear.", "First clause"),
    ("Una frase. Poi un'altra frase.", "Una frase"),
    ("   spaces \n and   newlines   ", "spaces and newlines"),
])
def test_derived_title_is_the_first_clause(statement, expected):
    assert derive_title(statement) == expected


def test_derived_title_is_cut_at_a_word_and_a_stored_title_wins():
    long = "parola " * 60
    derived = derive_title(long)
    assert len(derived) <= TITLE_CHARS and derived.endswith("…") and not derived.endswith(" …")
    assert derive_title(long, "Titolo scelto") == "Titolo scelto"


# -- digest -----------------------------------------------------------------------


def test_digest_lists_constraints_and_high_impact_only_project_first_then_global(service):
    c1 = save(service, "Never edit generated files.", type="constraint", paths=["gen/**"])
    h1 = save(service, "The release goes through Jenkins.", impact="high", title="Release via Jenkins")
    save(service, "A low-impact fact nobody needs listed.", impact="low")
    save(service, "A fact with no impact set.")
    g1 = save(service, "Use the signature on every commit.", type="preference", impact="high", project_id="__global__")
    other = save(service, "Belongs to another project.", type="constraint", project_id="prj-b")
    closed = save(service, "Superseded rule.", type="constraint")
    save(service, "Its replacement.", type="constraint", supersedes=closed)

    result = service.digest(CALLER, project_id=PROJECT)
    ids = [item["id"] for item in result["items"]]
    assert other not in ids and closed not in ids
    assert ids[0] != g1 and ids[-1] == g1                       # the project first, global last
    assert c1 in ids and h1 in ids and len(ids) == 4            # constraint, high impact, replacement, global
    assert ids.index(c1) < ids.index(h1)                       # constraints before the rest
    assert result["eligible"] == 4 and result["active"] == 6 and result["truncated"] is False
    by_id = {item["id"]: item for item in result["items"]}
    assert by_id[h1]["title"] == "Release via Jenkins"
    assert by_id[c1]["title"] == "Never edit generated files" and by_id[c1]["paths"] == ["gen/**"]
    assert by_id[g1]["global"] is True and by_id[c1]["global"] is False
    text = result["text"]
    assert text.splitlines()[0].startswith("llm-memory, project prj-a: 4 of 4 key memories shown (6 active)")
    assert f"- {c1[:8]} constraint: Never edit generated files [gen/**]" in text
    assert f"- {g1[:8]} preference/high (global): " in text
    assert "Belongs to another project" not in text


def test_digest_without_global_and_with_nothing_to_show(service):
    save(service, "A global rule.", type="constraint", project_id="__global__")
    assert service.digest(CALLER, project_id=PROJECT, include_global=False)["items"] == []
    assert service.digest(CALLER, project_id=PROJECT)["shown"] == 1
    empty = service.digest(CALLER, project_id="prj-b", include_global=False)
    assert empty["items"] == [] and "0 of 0" in empty["text"]


def test_digest_respects_limit_and_budget(service):
    for number in range(12):
        save(service, f"Constraint number {number} " + "with words " * 10, type="constraint")
    limited = service.digest(CALLER, project_id=PROJECT, limit=5)
    assert limited["shown"] == 5 and limited["eligible"] == 12 and limited["truncated"] is True
    tight = service.digest(CALLER, project_id=PROJECT, budget_chars=700)
    assert len(tight["text"]) <= 700 and tight["shown"] < 12 and tight["truncated"] is True


@pytest.mark.parametrize("arguments", [{"limit": 0}, {"limit": 101}, {"limit": "5"}, {"budget_chars": 499},
                                       {"budget_chars": 20001}, {"include_global": "no"}, {"project_id": "nope"}])
def test_digest_rejects_bad_arguments(service, arguments):
    with pytest.raises(ServiceError) as exc:
        service.digest(CALLER, **{"project_id": PROJECT, **arguments})
    assert exc.value.code in {"invalid_argument", "not_found"}


# -- /api/tool --------------------------------------------------------------------

TOKEN = "api-token-0123456789abcdef"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORY_STORE_PATH", str(tmp_path / "memory-v2.db"))
    monkeypatch.setenv("MEMORY_SQLITE_PATH", str(tmp_path / "no-v1.db"))
    monkeypatch.setenv("MEMORY_EMBEDDING", "off")
    monkeypatch.setenv("MCP_MEMORY_HOST", "127.0.0.1")
    monkeypatch.delenv("LLM_MEMORY_API_TOKEN", raising=False)
    monkeypatch.delenv("LLM_MEMORY_ADMIN_TOKEN", raising=False)
    with TestClient(http_server.app, base_url="http://127.0.0.1:8767") as test_client:
        yield test_client
    for name in ("runtime", "mcp_server", "sse_transport", "streamable_session_manager", "app_config"):
        monkeypatch.setattr(http_server, name, None)


def post(client, name, body, **kwargs):
    return client.post(f"/api/tool/{name}", json=body, **kwargs)


def test_api_runs_the_same_tools_as_mcp_without_a_session(client):
    assert post(client, "memory.projects", {"action": "create", "project_id": "prj-x"}).json()["ok"] is True
    saved = post(client, "save", {"project_id": "prj-x", "type": "constraint", "statement": "Never touch db/.",
                                  "paths": ["db/**/*.sql"], "agent_id": "hook"}).json()   # the memory. prefix is optional
    assert saved["ok"] and saved["created"]
    digest = post(client, "memory.digest", {"project_id": "prj-x"})
    assert digest.status_code == 200 and "Never touch db/" in digest.json()["text"]
    files = post(client, "memory.for_files", {"project_id": "prj-x", "paths": ["db/2027/x.sql"]}).json()
    assert [item["id"] for item in files["items"]] == [saved["id"]]
    recalled = post(client, "memory.recall", {"project_id": "prj-x", "query": "touch db"}).json()
    assert recalled["ok"] and recalled["items"][0]["id"] == saved["id"]


def test_api_maps_errors_to_status_codes(client):
    assert post(client, "memory.recall", {"project_id": "none", "query": "x"}).status_code == 404
    assert post(client, "memory.digest", {"project_id": "__global__", "limit": 0}).status_code == 400
    assert post(client, "memory.nope", {}).status_code == 404
    assert post(client, "memory.digest", {"project_id": "__global__", "surprise": 1}).status_code == 400
    assert client.post("/api/tool/memory.digest", content=b"not json").status_code == 400
    assert client.post("/api/tool/memory.digest", json=["a list"]).status_code == 400
    assert client.get("/api/tool/memory.digest").status_code == 405


def test_api_requires_the_api_token_when_one_is_set(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORY_STORE_PATH", str(tmp_path / "memory-v2.db"))
    monkeypatch.setenv("MEMORY_SQLITE_PATH", str(tmp_path / "no-v1.db"))
    monkeypatch.setenv("MEMORY_EMBEDDING", "off")
    monkeypatch.setenv("MCP_MEMORY_HOST", "127.0.0.1")
    monkeypatch.setenv("LLM_MEMORY_API_TOKEN", TOKEN)
    try:
        with TestClient(http_server.app, base_url="http://127.0.0.1:8767") as client:
            body = {"project_id": "__global__"}
            assert post(client, "memory.digest", body).status_code == 401
            assert post(client, "memory.digest", body, headers={"Authorization": "Bearer wrong"}).status_code == 401
            assert post(client, "memory.digest", body, headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    finally:
        for name in ("runtime", "mcp_server", "sse_transport", "streamable_session_manager", "app_config"):
            monkeypatch.setattr(http_server, name, None)
