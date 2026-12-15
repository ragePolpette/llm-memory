from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier

import pytest

from src.mcp_server import tools_v2
from src.store_v2 import schema
from src.store_v2.path_matching import matches, normalize_path
from src.store_v2.retrieval import HybridRetriever
from src.store_v2.service import Caller, MemoryServiceV2, ServiceError
from src.store_v2.store import MemoryStore

ACTOR = Caller("codex-job-123")
OTHER = Caller("claude-job-456")
PROJECT = "prj-a"


@pytest.fixture
def store(tmp_path):
    with_store = MemoryStore(tmp_path / "memory.db", use_sqlite_vec=False)
    for project in (PROJECT, "prj-b", schema.GLOBAL_PROJECT):
        with_store.ensure_project(project)
    yield with_store
    with_store.close()


@pytest.fixture
def service(store):
    return MemoryServiceV2(store, HybridRetriever(store))


def save(service, statement, *, project_id=PROJECT, paths=None, supersedes=None):
    return service.save(ACTOR, project_id=project_id, type="constraint", statement=statement,
                        paths=paths, supersedes=supersedes)["id"]


def test_relative_matching_dedup_scope_and_current_only(service):
    sql = save(service, "Portable SQL dialect.", paths=["db/**/*.sql", "db/*.sql"])
    glob = save(service, "Read templates cautiously.", paths=["views/**/item?12.xsl"])
    exact = save(service, "Not used anymore.", paths=["views/legacy.aspx"])
    old = save(service, "Old line-preservation rule.", paths=["db/*.sql"])
    new = save(service, "New line-preservation rule.", paths=["db/*.sql"], supersedes=old)
    save(service, "Other project only.", paths=["db/*.sql"], project_id="prj-b")
    scoped_global = save(service, "Global DB rule.", paths=["db/*.sql"], project_id=schema.GLOBAL_PROJECT)
    save(service, "No path scope.")
    result = service.for_files(ACTOR, project_id=PROJECT, paths=[
        r".\db\schema.sql", "db/schema.sql", "db/nested/deeper/migrate.sql",
        "views/itemA12.xsl", "views/itemAA12.xsl", "views/a/b/item012.xsl", "views/legacy.aspx",
        "sub/db/schema.sql", "DB/upper.sql",
    ])
    hits = {item["id"]: item for item in result["items"]}
    assert set(hits) == {sql, glob, exact, new, scoped_global}
    assert hits[sql]["matched_paths"] == ["db/schema.sql", "db/nested/deeper/migrate.sql"]
    assert hits[glob]["matched_paths"] == ["views/itemA12.xsl", "views/a/b/item012.xsl"]
    assert hits[exact]["matched_paths"] == ["views/legacy.aspx"]
    assert service.get(ACTOR, id=sql)["item"]["paths"] == ["db/**/*.sql", "db/*.sql"]
    only_project = service.for_files(ACTOR, project_id=PROJECT, paths=["db/schema.sql"], include_global=False)
    assert {item["id"] for item in only_project["items"]} == {sql, new}
    limited = service.for_files(ACTOR, project_id=PROJECT, paths=["db/schema.sql"], limit=1)
    assert limited["count"] == 1 and limited["truncated"]
    assert service.for_files(ACTOR, project_id=PROJECT, paths=["src/schema.py"])["items"] == []


@pytest.mark.parametrize("glob, path, expected", [
    ("app/[id]/page.tsx", "app/[id]/page.tsx", True),
    ("app/[id].tsx", "app/[id].tsx", True),
    ("app/[id].tsx", "app/i.tsx", False),  # [id] is not the character class "i" or "d"
    ("app/[[...slug]]/*.tsx", "app/[[...slug]]/page.tsx", True),
    ("app/**/[id].tsx", "app/a/b/[id].tsx", True),
    ("app/*.tsx", "app/[id].tsx", True),
])
def test_square_brackets_in_globs_are_literal(glob, path, expected):
    assert matches(path.split("/"), normalize_path(glob, pattern=True).split("/")) is expected


def test_identical_statement_with_different_path_does_not_get_dropped(service):
    plain = save(service, "Keep the build green.")
    first = save(service, "Keep the build green.", paths=["db/*.sql", "views/*.xsl"])
    assert first == save(service, "Keep the build green.", paths=["views/*.xsl", "db/*.sql", "db/*.sql"])
    second = save(service, "Keep the build green.", paths=["Db/*.sql", "views/*.xsl"])
    assert len({plain, first, second}) == 3


@pytest.mark.parametrize("bad", [[], "db/schema.sql", [12], ["../db/test.sql"], ["/home/file"],
                                 [r"C:\file.sql"], ["db//file.sql"], ["bad\x00name"], ["x"] * 51])
def test_bad_lookup_paths_are_rejected(service, bad):
    with pytest.raises(ServiceError) as err:
        service.for_files(ACTOR, project_id=PROJECT, paths=bad)
    assert err.value.code == "invalid_argument"


def test_invalid_glob_and_detected_credentials_are_not_stored(service):
    with pytest.raises(ServiceError, match="complete path segment"):
        save(service, "Bad glob.", paths=["db/test**.sql"])
    token = "ghp_" + "A" * 36
    with pytest.raises(ServiceError) as err:
        save(service, "Bad secret.", paths=[f"db/{token}.sql"])
    assert err.value.code == "secret_rejected" and token not in str(err.value.to_dict())
    assert service.list(ACTOR, project_id=PROJECT, kind="memory")["count"] == 0


def test_claim_renew_takeover_release_and_isolation(service, monkeypatch):
    now = datetime(2026, 12, 14, tzinfo=timezone.utc)
    monkeypatch.setattr("src.store_v2.service._now", lambda: now)
    primary = {"project_id": PROJECT, "worktree": r"machine-a\task"}
    first = service.claim(ACTOR, **primary, ttl_minutes=5)["claim"]
    blocked = service.claim(OTHER, **primary)
    assert blocked == {"acquired": False, "claim": first}
    assert not service.release(OTHER, **primary)["released"]
    assert service.claim(OTHER, project_id="prj-b", worktree="machine-a/task")["acquired"]
    assert service.claims(ACTOR, project_id=PROJECT, worktree="different")["items"] == []
    now += timedelta(minutes=3)
    renewed = service.claim(ACTOR, **primary, ttl_minutes=6)["claim"]
    assert renewed["claimed_at"] == first["claimed_at"]
    assert renewed["expires_at"] == (now + timedelta(minutes=6)).isoformat()
    now += timedelta(minutes=6)
    assert service.claims(ACTOR, project_id=PROJECT)["items"] == []
    assert service.release(ACTOR, **primary) == {"released": False, "claim": None}
    assert service.claim(OTHER, **primary)["claim"]["agent_id"] == OTHER.actor
    assert service.release(OTHER, **primary)["released"]
    assert not service.release(OTHER, **primary)["released"]


@pytest.mark.parametrize("invalid", [0, 1441, True, "60"])
def test_claim_ttl_and_agent_requirements(service, invalid):
    args = {"project_id": PROJECT, "worktree": "tree"}
    with pytest.raises(ServiceError, match="ttl_minutes"):
        service.claim(ACTOR, ttl_minutes=invalid, **args)
    assert tools_v2.call(service, "memory.claim", args).isError
    with pytest.raises(ServiceError, match="global project"):
        service.claim(ACTOR, project_id=schema.GLOBAL_PROJECT, worktree="tree")


def test_two_store_connections_race_for_one_claim(store):
    second = MemoryStore(Path(store.db_path), use_sqlite_vec=False)
    start = Barrier(2)

    def try_claim(db, actor):
        service = MemoryServiceV2(db, HybridRetriever(db))
        start.wait(timeout=3)
        return service.claim(actor, project_id=PROJECT, worktree="tree")

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(try_claim, store, ACTOR)
            b = pool.submit(try_claim, second, OTHER)
            results = [a.result(timeout=5), b.result(timeout=5)]
        assert sorted(result["acquired"] for result in results) == [False, True]
        assert results[0]["claim"] == results[1]["claim"]
    finally:
        second.close()


def test_upgrading_a_v2_db_preserves_unscoped_memories(tmp_path, monkeypatch):
    path = tmp_path / "previous.db"
    with monkeypatch.context() as patch:
        patch.setattr(schema, "MIGRATIONS", schema.MIGRATIONS[:2])
        patch.setattr(schema, "LATEST_VERSION", 2)
        old = MemoryStore(path, use_sqlite_vec=False)
        old.ensure_project(PROJECT)
        old._conn.execute(
            "INSERT INTO memories(id, project_id, type, statement, source, actor, content_hash,"
            " created_at, updated_at, valid_from) VALUES ('old', ?, 'fact', 'Old note', 'agent', 'test', 'hash',"
            " '2026-01-01', '2026-01-01', '2026-01-01')", (PROJECT,),
        )
        old.close()
    updated = MemoryStore(path, use_sqlite_vec=False)
    try:
        assert updated.get_memory("old")["paths"] == []
        assert updated.get_memory("old")["statement"] == "Old note"
        assert updated._read("PRAGMA user_version")[0][0] == schema.LATEST_VERSION
    finally:
        updated.close()
