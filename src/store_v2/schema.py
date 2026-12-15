"""Schema of the v2 store, as numbered migrations tracked in PRAGMA user_version.

Each migration runs once, in order, inside one transaction. Never edit a migration
that has shipped: add a new one. A migration is SQL text or a function of the connection.

The schema needs SQLite with FTS5 and nothing newer than SQLite 3.37. Migration 1 first
shipped contentless FTS5 tables (contentless_delete=1, SQLite 3.43+), which kept the
store from starting on Debian 12 and Ubuntu 22.04. It was changed, as the one exception
to the rule above, to create ordinary FTS5 tables; migration 2 converts the databases
created by the first version, rebuilding the index from the base tables.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Callable, Union

GLOBAL_PROJECT = "__global__"

Migration = Union[str, Callable[[sqlite3.Connection], None]]

MIGRATIONS: list[tuple[int, Migration]] = [
    (
        1,
        """
        CREATE TABLE projects (
            project_id   TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            description  TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at   TEXT NOT NULL,
            updated_at   TEXT NOT NULL
        );

        -- Raw episodic notes. Never edited after insert; they expire unless a memory cites them.
        -- Identical notes are kept: the same event happening twice is signal (recurrence).
        CREATE TABLE episodes (
            id            TEXT PRIMARY KEY,
            project_id    TEXT NOT NULL REFERENCES projects(project_id),
            event_type    TEXT NOT NULL,
            content       TEXT NOT NULL,
            context       TEXT NOT NULL DEFAULT '',
            tags_json     TEXT NOT NULL DEFAULT '[]',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            agent_id      TEXT NOT NULL,
            session_id    TEXT,
            source        TEXT NOT NULL DEFAULT 'agent',
            content_hash  TEXT NOT NULL,
            created_at    TEXT NOT NULL,
            expires_at    TEXT
        );
        CREATE INDEX ix_episodes_hash ON episodes(project_id, content_hash);
        CREATE INDEX ix_episodes_project_time ON episodes(project_id, created_at DESC);
        CREATE INDEX ix_episodes_expiry ON episodes(expires_at) WHERE expires_at IS NOT NULL;

        -- Structured memories: decisions, lessons, facts, constraints, preferences.
        -- A contradiction closes the old row (valid_to, superseded_by); rows are not deleted.
        CREATE TABLE memories (
            id            TEXT PRIMARY KEY,
            project_id    TEXT NOT NULL REFERENCES projects(project_id),
            type          TEXT NOT NULL CHECK (type IN ('decision','lesson','fact','constraint','preference')),
            statement     TEXT NOT NULL,
            why           TEXT NOT NULL DEFAULT '',
            how           TEXT NOT NULL DEFAULT '',
            impact        TEXT CHECK (impact IS NULL OR impact IN ('low','medium','high')),
            impact_note   TEXT NOT NULL DEFAULT '',
            tags_json     TEXT NOT NULL DEFAULT '[]',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            source        TEXT NOT NULL CHECK (source IN ('agent','human','distilled','migrated')),
            actor         TEXT NOT NULL,
            confidence    REAL NOT NULL DEFAULT 0.5 CHECK (confidence BETWEEN 0 AND 1),
            content_hash  TEXT NOT NULL,
            created_at    TEXT NOT NULL,
            updated_at    TEXT NOT NULL,
            valid_from    TEXT NOT NULL,
            valid_to      TEXT,
            superseded_by TEXT REFERENCES memories(id),
            last_used_at  TEXT
        );
        CREATE UNIQUE INDEX ux_memories_hash_active ON memories(project_id, content_hash) WHERE valid_to IS NULL;
        CREATE INDEX ix_memories_project_active ON memories(project_id, valid_to, updated_at DESC);

        -- Provenance of a memory: episodes, other memories or external references.
        CREATE TABLE memory_sources (
            memory_id   TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
            source_kind TEXT NOT NULL CHECK (source_kind IN ('episode','memory','external')),
            source_ref  TEXT NOT NULL,
            PRIMARY KEY (memory_id, source_kind, source_ref)
        );
        CREATE INDEX ix_memory_sources_ref ON memory_sources(source_kind, source_ref);

        -- Same shape as v1 so ids and the /admin/audit contract survive the migration.
        CREATE TABLE audit_log (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_id     TEXT,
            action       TEXT NOT NULL,
            actor        TEXT NOT NULL,
            reason       TEXT,
            payload_json TEXT NOT NULL,
            created_at   TEXT NOT NULL
        );
        CREATE INDEX ix_audit_entry ON audit_log(entry_id, created_at DESC);
        CREATE INDEX ix_audit_created ON audit_log(created_at DESC);

        CREATE TABLE embedding_versions (
            version_id  TEXT PRIMARY KEY,
            provider    TEXT NOT NULL,
            model       TEXT NOT NULL,
            dim         INTEGER NOT NULL,
            config_json TEXT NOT NULL DEFAULT '{}',
            created_at  TEXT NOT NULL,
            active      INTEGER NOT NULL DEFAULT 0
        );
        CREATE UNIQUE INDEX ux_embedding_versions_active ON embedding_versions(active) WHERE active = 1;

        -- Canonical vector storage (float32 little endian). The sqlite-vec index, when
        -- available, is derived from this table and can be rebuilt at any time.
        CREATE TABLE embeddings (
            item_kind  TEXT NOT NULL CHECK (item_kind IN ('episode','memory')),
            item_id    TEXT NOT NULL,
            version_id TEXT NOT NULL REFERENCES embedding_versions(version_id),
            project_id TEXT NOT NULL,
            vector     BLOB NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (item_kind, item_id, version_id)
        );
        CREATE INDEX ix_embeddings_scope ON embeddings(version_id, project_id);

        -- Full-text indexes over the text an agent searches, written by the store in the
        -- same transaction as the row; the *_fts_map tables link FTS rowids to item ids.
        CREATE VIRTUAL TABLE episodes_fts USING fts5(
            content, context, tags,
            tokenize='unicode61 remove_diacritics 2 tokenchars ''-_'''
        );
        CREATE TABLE episodes_fts_map (rowid INTEGER PRIMARY KEY, episode_id TEXT NOT NULL UNIQUE);

        CREATE VIRTUAL TABLE memories_fts USING fts5(
            statement, why, how, tags,
            tokenize='unicode61 remove_diacritics 2 tokenchars ''-_'''
        );
        CREATE TABLE memories_fts_map (rowid INTEGER PRIMARY KEY, memory_id TEXT NOT NULL UNIQUE);

        CREATE TABLE links (
            item_id   TEXT NOT NULL,
            target_id TEXT NOT NULL,
            relation  TEXT NOT NULL,
            PRIMARY KEY (item_id, target_id, relation)
        );
        """,
    ),
]

_FTS_TOKENIZE = "tokenize='unicode61 remove_diacritics 2 tokenchars ''-_'''"

# fts table -> (columns, rowid map table, map id column, base row query, row -> column values)
_FTS_TABLES = {
    "episodes_fts": (
        "content, context, tags", "episodes_fts_map", "episode_id",
        "SELECT content, context, tags_json FROM episodes WHERE id = ?",
        lambda row: (row[0], row[1], " ".join(json.loads(row[2] or "[]"))),
    ),
    "memories_fts": (
        "statement, why, how, tags", "memories_fts_map", "memory_id",
        "SELECT statement, why, how, tags_json FROM memories WHERE id = ?",
        lambda row: (row[0], row[1], row[2], " ".join(json.loads(row[3] or "[]"))),
    ),
}


def _rebuild_contentless_fts(conn: sqlite3.Connection) -> None:
    """Replace contentless FTS5 tables (SQLite 3.43+ only) with ordinary ones.

    Contentless tables keep no text, so the new index is filled from the base tables
    through the rowid maps, keeping every rowid. Databases created by the current
    migration 1 have nothing to convert.
    """

    for table, (columns, map_table, map_column, select, values) in _FTS_TABLES.items():
        row = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()
        if row is None or "contentless_delete" not in (row[0] or ""):
            continue
        rows = []
        for rowid, item_id in conn.execute(f"SELECT rowid, {map_column} FROM {map_table}").fetchall():
            base = conn.execute(select, (item_id,)).fetchone()
            if base is not None:
                rows.append((rowid, *values(base)))
        try:
            conn.execute(f"DROP TABLE {table}")
        except sqlite3.OperationalError as exc:
            raise RuntimeError(
                f"{table} was created by SQLite 3.43 or newer and SQLite {sqlite3.sqlite_version} cannot convert "
                f"it: open the database once with a newer SQLite to migrate it ({exc})"
            ) from exc
        conn.execute(f"CREATE VIRTUAL TABLE {table} USING fts5({columns}, {_FTS_TOKENIZE})")
        marks = ",".join("?" for _ in range(columns.count(",") + 2))
        conn.executemany(f"INSERT INTO {table}(rowid, {columns}) VALUES ({marks})", rows)


MIGRATIONS.append((2, _rebuild_contentless_fts))
MIGRATIONS.append((3, """
    ALTER TABLE memories ADD COLUMN paths_json TEXT NOT NULL DEFAULT '[]';
    CREATE INDEX ix_memories_scoped_paths ON memories(project_id, updated_at DESC, id)
        WHERE valid_to IS NULL AND paths_json <> '[]';

    CREATE TABLE worktree_claims (
        project_id TEXT NOT NULL REFERENCES projects(project_id),
        worktree   TEXT NOT NULL,
        agent_id   TEXT NOT NULL,
        claimed_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        PRIMARY KEY (project_id, worktree)
    );
    CREATE INDEX ix_worktree_claims_expiry ON worktree_claims(expires_at);
"""))


def _add_memory_title(conn: sqlite3.Connection) -> None:
    """Memories get a short title, searched first; the full-text index is rebuilt with that column."""

    conn.execute("ALTER TABLE memories ADD COLUMN title TEXT NOT NULL DEFAULT ''")
    rows = conn.execute(
        "SELECT map.rowid, m.statement, m.why, m.how, m.tags_json FROM memories_fts_map map"
        " JOIN memories m ON m.id = map.memory_id"
    ).fetchall()
    conn.execute("DROP TABLE memories_fts")
    conn.execute(f"CREATE VIRTUAL TABLE memories_fts USING fts5(title, statement, why, how, tags, {_FTS_TOKENIZE})")
    conn.executemany(
        "INSERT INTO memories_fts(rowid, title, statement, why, how, tags) VALUES (?,?,?,?,?,?)",
        [(row[0], "", row[1], row[2], row[3], " ".join(json.loads(row[4] or "[]"))) for row in rows],
    )


MIGRATIONS.append((4, _add_memory_title))

LATEST_VERSION = MIGRATIONS[-1][0]


def apply_migrations(conn: sqlite3.Connection) -> int:
    """Bring the database to the latest schema version. Returns the version reached."""

    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current > LATEST_VERSION:
        raise RuntimeError(
            f"database schema version {current} is newer than this code supports ({LATEST_VERSION})"
        )
    for version, sql in MIGRATIONS:
        if version <= current:
            continue
        conn.execute("BEGIN IMMEDIATE")
        try:
            # Another process may have migrated while this connection waited for the lock.
            if conn.execute("PRAGMA user_version").fetchone()[0] >= version:
                conn.execute("COMMIT")
                continue
            if callable(sql):
                sql(conn)
            else:
                for statement in _split_statements(sql):
                    conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {version}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    return conn.execute("PRAGMA user_version").fetchone()[0]


def _split_statements(sql: str) -> list[str]:
    # executescript() would commit on its own; split so the migration stays one transaction.
    statements: list[str] = []
    buffer: list[str] = []
    for line in sql.splitlines():
        stripped = line.strip()
        if stripped.startswith("--"):
            continue
        buffer.append(line)
        candidate = "\n".join(buffer)
        if stripped.endswith(";") and sqlite3.complete_statement(candidate):
            statements.append(candidate.strip())
            buffer = []
    if "".join(buffer).strip():
        statements.append("\n".join(buffer).strip())
    return statements
