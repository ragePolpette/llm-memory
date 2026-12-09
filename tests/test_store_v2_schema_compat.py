"""The v2 schema must work on the SQLite of Debian 12 / Ubuntu 22.04 (3.37-3.40).

Databases created by the first migration 1 (contentless FTS5 tables, SQLite 3.43+)
are converted by migration 2 without losing search results or rowids.
"""

import json
import sqlite3

import pytest

from src.store_v2.schema import LATEST_VERSION, MIGRATIONS, apply_migrations, _split_statements
from src.store_v2.store import AuditRecord, Episode, MemoryStore

CONTENTLESS = sqlite3.sqlite_version_info >= (3, 43, 0)


def test_schema_uses_no_feature_newer_than_sqlite_3_37():
    first = MIGRATIONS[0][1]
    assert "contentless" not in first
    assert "content=''" not in first


def _legacy_database(path):
    """A database as the first migration 1 created it, with one episode and one memory."""

    legacy_sql = MIGRATIONS[0][1].replace(
        "content, context, tags,\n", "content, context, tags,\n            content='', contentless_delete=1,\n"
    ).replace(
        "statement, why, how, tags,\n", "statement, why, how, tags,\n            content='', contentless_delete=1,\n"
    )
    assert legacy_sql.count("contentless_delete") == 2
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("BEGIN")
    for statement in _split_statements(legacy_sql):
        conn.execute(statement)
    conn.execute("PRAGMA user_version = 1")
    now = "2026-11-01T00:00:00+00:00"
    conn.execute("INSERT INTO projects VALUES ('demo','demo','','{}',?,?)", (now, now))
    conn.execute(
        "INSERT INTO episodes(id, project_id, event_type, content, context, tags_json, metadata_json, agent_id,"
        " content_hash, created_at) VALUES ('ep1','demo','error','deploy fallito ERR-4521','pipeline',?, '{}','t','h',?)",
        (json.dumps(["ci"]), now),
    )
    conn.execute(
        "INSERT INTO memories(id, project_id, type, statement, why, source, actor, content_hash, created_at, updated_at,"
        " valid_from) VALUES ('m1','demo','decision','Usiamo SQLite','un solo file','agent','t','h2',?,?,?)",
        (now, now, now),
    )
    conn.execute("INSERT INTO episodes_fts_map(rowid, episode_id) VALUES (7, 'ep1')")
    conn.execute("INSERT INTO episodes_fts(rowid, content, context, tags) VALUES (7, 'deploy fallito ERR-4521', 'pipeline', 'ci')")
    conn.execute("INSERT INTO memories_fts_map(rowid, memory_id) VALUES (3, 'm1')")
    conn.execute("INSERT INTO memories_fts(rowid, statement, why, how, tags) VALUES (3, 'Usiamo SQLite', 'un solo file', '', '')")
    conn.execute("COMMIT")
    conn.close()


@pytest.mark.skipif(not CONTENTLESS, reason="creating the legacy tables needs SQLite 3.43+")
def test_migration_2_converts_contentless_tables(tmp_path):
    path = tmp_path / "legacy.db"
    _legacy_database(path)

    store = MemoryStore(path, use_sqlite_vec=False)
    try:
        assert store._read("PRAGMA user_version")[0][0] == LATEST_VERSION
        for table in ("episodes_fts", "memories_fts"):
            sql = store._read("SELECT sql FROM sqlite_master WHERE name = ?", (table,))[0][0]
            assert "contentless" not in sql
        assert [h.id for h in store.search_text("ERR-4521", ["demo"])] == ["ep1"]
        assert [h.id for h in store.search_text("pipeline", ["demo"], kinds=["episode"])] == ["ep1"]
        assert [h.id for h in store.search_text("file", ["demo"], kinds=["memory"])] == ["m1"]
        assert store._read("SELECT rowid FROM episodes_fts WHERE episodes_fts MATCH 'ci'")[0][0] == 7

        # deletes keep working after the conversion (episode expiry)
        store._conn.execute("UPDATE episodes SET expires_at = '2000-01-01T00:00:00+00:00'")
        assert store.expire_episodes() == 1
        assert store.search_text("ERR-4521", ["demo"]) == []

        # new writes are indexed too
        store.add_episode(Episode(project_id="demo", event_type="observation", content="nuovo ERR-9999", agent_id="t"),
                          audit=AuditRecord(action="note", actor="t"))
        assert len(store.search_text("ERR-9999", ["demo"])) == 1
    finally:
        store.close()


def test_migration_2_is_a_no_op_on_current_databases(tmp_path):
    conn = sqlite3.connect(tmp_path / "new.db", isolation_level=None)
    assert apply_migrations(conn) == LATEST_VERSION
    before = conn.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall()
    conn.execute("PRAGMA user_version = 1")
    assert apply_migrations(conn) == LATEST_VERSION
    assert conn.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall() == before
