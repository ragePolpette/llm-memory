"""Memory titles, and a recall budget that skips and clips instead of stopping at the first long item."""

from __future__ import annotations

import pytest

from src.store_v2 import schema
from src.store_v2.retrieval import HybridRetriever
from src.store_v2.service import Caller, MemoryServiceV2, ServiceError
from src.store_v2.store import MemoryStore, SearchHit

CALLER = Caller("test-agent")
PROJECT = "prj-a"


@pytest.fixture
def store(tmp_path):
    with_store = MemoryStore(tmp_path / "memory.db", use_sqlite_vec=False)
    with_store.ensure_project(PROJECT)
    yield with_store
    with_store.close()


@pytest.fixture
def service(store):
    return MemoryServiceV2(store, HybridRetriever(store))


def save(service, statement, **extra):
    return service.save(CALLER, project_id=PROJECT, type="fact", statement=statement, **extra)["id"]


# -- title ------------------------------------------------------------------------


def test_title_is_stored_returned_and_searched(service, store):
    memory_id = save(service, "Aggiungere disable-dco al profilo esportato.", title="Ripristino della VPN dello studio")
    assert service.get(CALLER, id=memory_id)["item"]["title"] == "Ripristino della VPN dello studio"
    assert service.list(CALLER, project_id=PROJECT, kind="memory")["items"][0]["title"].startswith("Ripristino")
    # the word exists only in the title: the full-text index must include it
    assert [hit.id for hit in store.search_text("VPN", [PROJECT])] == [memory_id]
    recalled = service.recall(CALLER, query="VPN studio", project_id=PROJECT)["items"][0]
    assert recalled["id"] == memory_id and recalled["title"].startswith("Ripristino")


def test_title_leads_the_text_sent_for_embedding(service, store):
    save(service, "Aggiungere disable-dco al profilo esportato.", title="Ripristino della VPN dello studio")
    version = store.register_embedding_version(provider="test", model="m", dim=4)
    (_, _, text), = store.missing_embeddings(version, limit=10)
    assert text.splitlines()[0] == "Ripristino della VPN dello studio"
    assert "disable-dco" in text


def test_title_rules(service):
    assert save(service, "No title is fine.") and save(service, "Blank title is fine too.", title="   ")
    with pytest.raises(ServiceError) as too_long:
        save(service, "A.", title="x" * 121)
    assert too_long.value.code == "invalid_argument"
    with pytest.raises(ServiceError) as two_lines:
        save(service, "B.", title="first\nsecond")
    assert two_lines.value.code == "invalid_argument"
    with pytest.raises(ServiceError) as secret:
        save(service, "C.", title="token " + "ghp_" + "a1B2c3D4e5" * 4)
    assert secret.value.code == "secret_rejected"


def test_upgrading_a_v3_db_keeps_memories_searchable(tmp_path, monkeypatch):
    path = tmp_path / "v3.db"
    with monkeypatch.context() as patch:
        patch.setattr(schema, "MIGRATIONS", schema.MIGRATIONS[:3])
        patch.setattr(schema, "LATEST_VERSION", 3)
        old = MemoryStore(path, use_sqlite_vec=False)
        old.ensure_project(PROJECT)
        conn = old._conn
        conn.execute(
            "INSERT INTO memories(id, project_id, type, statement, why, tags_json, source, actor, content_hash,"
            " created_at, updated_at, valid_from) VALUES ('old', ?, 'fact', 'Il database usa PostgreSQL', 'storico',"
            " '[\"db\"]', 'agent', 'test', 'hash', '2026-01-01', '2026-01-01', '2026-01-01')", (PROJECT,),
        )
        rowid = conn.execute("INSERT INTO memories_fts_map(memory_id) VALUES ('old')").lastrowid
        conn.execute("INSERT INTO memories_fts(rowid, statement, why, how, tags) VALUES (?,?,?,?,?)",
                     (rowid, "Il database usa PostgreSQL", "storico", "", "db"))
        old.close()
    store = MemoryStore(path, use_sqlite_vec=False)
    try:
        assert store._read("PRAGMA user_version")[0][0] == schema.LATEST_VERSION >= 4
        assert store.get_memory("old")["title"] == ""
        assert [hit.id for hit in store.search_text("PostgreSQL", [PROJECT])] == ["old"]
        assert [hit.id for hit in store.search_text("db", [PROJECT])] == ["old"]  # tags survive the rebuild
        service = MemoryServiceV2(store, HybridRetriever(store))
        new_id = save(service, "Nuova nota.", title="Titolo nuovo")
        assert [hit.id for hit in store.search_text("Titolo", [PROJECT])] == [new_id]
    finally:
        store.close()


# -- budget -----------------------------------------------------------------------


def seeded(service, texts):
    return [save(service, text) for text in texts]


def pinned(store, monkeypatch, ids):
    """Fix the text ranking so the test controls the order the budget sees."""
    monkeypatch.setattr(store, "search_text", lambda *a, **k: [SearchHit("memory", i, PROJECT, 1.0 - n / 10)
                                                                for n, i in enumerate(ids)])


def test_budget_skips_a_long_item_and_keeps_shorter_ones_below(service, store, monkeypatch):
    short_a, long_b, short_c = seeded(service, ["a " * 20, "b " * 400, "c " * 20])
    pinned(store, monkeypatch, [short_a, long_b, short_c])
    result = HybridRetriever(store).recall("q", [PROJECT], budget_chars=300)
    assert [item.id for item in result.items] == [short_a, short_c]
    assert result.truncated is True


def test_first_item_is_returned_even_when_it_alone_exceeds_the_budget(service, store, monkeypatch):
    long_a, short_b = seeded(service, ["a " * 400, "b " * 10])
    pinned(store, monkeypatch, [long_a, short_b])
    result = HybridRetriever(store).recall("q", [PROJECT], budget_chars=300)
    assert [item.id for item in result.items] == [long_a]


def test_max_item_chars_clips_long_items_so_more_fit(service, store, monkeypatch):
    ids = seeded(service, [f"{n} " + "x " * 450 for n in range(3)])
    pinned(store, monkeypatch, ids)
    unclipped = HybridRetriever(store).recall("q", [PROJECT], budget_chars=1000)
    clipped = HybridRetriever(store).recall("q", [PROJECT], budget_chars=1000, max_item_chars=300)
    assert len(unclipped.items) == 1 and len(clipped.items) == 3
    assert all(item.clipped and item.text.endswith(" […]") and len(item.text) <= 305 for item in clipped.items)
    assert not any(item.clipped for item in unclipped.items)


def test_service_clips_by_default_and_reports_it(service, store):
    episode = service.note(CALLER, project_id=PROJECT, content="trova " + "riga di appunti " * 300)["id"]
    item = service.recall(CALLER, query="trova", project_id=PROJECT)["items"][0]
    assert item["id"] == episode and item["clipped"] is True and len(item["text"]) <= 1505
    assert len(service.get(CALLER, id=episode)["item"]["content"]) > 4000  # memory.get returns it whole
    whole = service.recall(CALLER, query="trova", project_id=PROJECT, max_item_chars=20000)["items"][0]
    assert "clipped" not in whole and len(whole["text"]) > 4000


@pytest.mark.parametrize("value", [199, 20001, "1500", True, 1.5])
def test_max_item_chars_is_validated(service, value):
    with pytest.raises(ServiceError) as exc:
        service.recall(CALLER, query="x", project_id=PROJECT, max_item_chars=value)
    assert exc.value.code == "invalid_argument"
