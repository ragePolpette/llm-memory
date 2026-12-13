"""Embedding adapter, background indexer and hybrid recall of the v2 store."""

from __future__ import annotations

import builtins
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import ModuleType

import pytest

from src.mcp_server import tools_v2
from src.store_v2.embedding_privacy import WITHHELD
from src.store_v2.embeddings import EmbeddingError, EmbeddingSettings, OpenAICompatibleEmbeddings
from src.store_v2.indexer import EmbeddingIndexer
from src.store_v2.retrieval import HybridRetriever
from src.store_v2.runtime import RuntimeSettings, build_runtime
from src.store_v2.schema import GLOBAL_PROJECT
from src.store_v2.store import AuditRecord, Episode, Memory, MemoryStore

PROJECT = "prj-a"


# -- a fake OpenAI-compatible server ---------------------------------------------


class FakeServer:
    def __init__(self, dim: int = 4):
        self.dim = dim
        self.requests: list[dict] = []
        self.script: list[int] = []  # status codes to answer before succeeding
        self.wrong_dim = False
        self.reverse = False
        self.retry_after = "0"
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
                if server.script:
                    code = server.script.pop(0)
                    self.send_response(code)
                    if code == 429:
                        self.send_header("Retry-After", server.retry_after)
                    self.end_headers()
                    self.wfile.write(b'{"error": "nope"}')
                    return
                dim = server.dim + (1 if server.wrong_dim else 0)
                data = [{"index": i, "embedding": [float(i + 1)] * dim} for i in range(len(body["input"]))]
                if server.reverse:
                    data.reverse()
                payload = json.dumps({"data": data}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def local_engine(monkeypatch):
    # The public test suite doesn't install the private package. Use its narrow API
    # contract; a separate opt-in test exercises the compiled wheel when installed.
    pkg = ModuleType("anon_core")
    engine = ModuleType("anon_core.engine")
    engine.anonymize_text = lambda text, mapping: (text, None)
    engine.verify = lambda texts, mapping: []
    monkeypatch.setitem(sys.modules, "anon_core", pkg)
    monkeypatch.setitem(sys.modules, "anon_core.engine", engine)
    return engine


@pytest.fixture
def server(local_engine):
    srv = FakeServer()
    yield srv
    srv.close()


def _client(server, **overrides):
    settings = EmbeddingSettings(base_url=server.url, model="test-model", dim=4, api_key_env="LLM_MEMORY_TEST_KEY",
                                 max_retries=2, **overrides)
    return OpenAICompatibleEmbeddings(settings, _sleep=lambda _s: None)


def test_adapter_sends_openai_compatible_request(server, monkeypatch):
    monkeypatch.setenv("LLM_MEMORY_TEST_KEY", "k-123")
    client = _client(server, batch_size=2)
    vectors = client.embed_documents(["uno", "due", "tre"])
    assert vectors == [[1.0] * 4, [2.0] * 4, [1.0] * 4]  # two batches: 2 + 1
    first = server.requests[0]
    assert first["path"] == "/v1/embeddings" and first["auth"] == "Bearer k-123"
    assert first["body"]["model"] == "test-model" and first["body"]["dimensions"] == 4
    assert first["body"]["input"] == ["uno", "due"]


def test_adapter_query_prefix_and_no_auth_without_key(server, monkeypatch):
    monkeypatch.delenv("LLM_MEMORY_TEST_KEY", raising=False)
    client = _client(server, query_prefix="Q: ", send_dimensions=False)
    client.embed_query("dove sta il db?")
    request = server.requests[0]
    assert request["auth"] is None
    assert request["body"]["input"] == ["Q: dove sta il db?"] and "dimensions" not in request["body"]


def test_adapter_orders_by_index(server):
    server.reverse = True
    assert _client(server).embed_documents(["a", "b"]) == [[1.0] * 4, [2.0] * 4]


def test_adapter_retries_rate_limits_and_server_errors(server):
    server.script = [429, 503]
    assert _client(server).embed_documents(["x"]) == [[1.0] * 4]
    assert len(server.requests) == 3


def test_adapter_gives_up_and_does_not_retry_client_errors(server):
    server.script = [500, 500, 500]
    with pytest.raises(EmbeddingError, match="HTTP 500"):
        _client(server).embed_documents(["x"])
    for code in (400, 501):  # not transient: one request only
        server.requests.clear()
        server.script = [code]
        with pytest.raises(EmbeddingError, match=f"HTTP {code}"):
            _client(server).embed_documents(["x"])
        assert len(server.requests) == 1


def test_query_embedding_fails_fast(server):
    # a recall waits for its query vector: one retry at most, never a long Retry-After
    server.script = [503, 503]
    with pytest.raises(EmbeddingError, match="HTTP 503"):
        _client(server).embed_query("x")
    assert len(server.requests) == 2
    server.requests.clear()
    server.script = [503]
    assert _client(server).embed_query("x") == [1.0] * 4
    server.requests.clear()
    server.script = [429]
    server.retry_after = "30"
    with pytest.raises(EmbeddingError, match="HTTP 429"):
        _client(server).embed_query("x")
    assert len(server.requests) == 1


def test_adapter_rejects_wrong_dimension(server):
    server.wrong_dim = True
    with pytest.raises(EmbeddingError, match="dimension"):
        _client(server).embed_query("x")


def test_adapter_unreachable_provider(local_engine):
    settings = EmbeddingSettings(base_url="http://127.0.0.1:9/v1", dim=4, max_retries=1, timeout_s=1)
    with pytest.raises(EmbeddingError):
        OpenAICompatibleEmbeddings(settings, _sleep=lambda _s: None).embed_query("x")


def test_settings_from_env():
    settings = EmbeddingSettings.from_env({
        "MEMORY_EMBEDDING_BASE_URL": "http://localhost:11434/v1/",
        "MEMORY_EMBEDDING_MODEL": "nomic-embed-text",
        "MEMORY_EMBEDDING_DIM": "768",
        "MEMORY_EMBEDDING_API_KEY_ENV": "",
        "MEMORY_EMBEDDING_SEND_DIMENSIONS": "false",
    })
    assert settings.base_url == "http://localhost:11434/v1" and settings.provider == "localhost:11434"
    assert settings.dim == 768 and settings.send_dimensions is False
    assert settings.api_key_env == ""  # set but empty: no key is sent, not the Fireworks default
    defaults = EmbeddingSettings.from_env({})
    assert defaults.model == "fireworks/qwen3-embedding-8b" and defaults.dim == 1024
    assert defaults.provider == "api.fireworks.ai" and defaults.api_key_env == "FIREWORKS_API_KEY"
    assert defaults.query_timeout_s == 5.0 and defaults.query_max_retries == 1
    tuned = EmbeddingSettings.from_env({"MEMORY_EMBEDDING_QUERY_TIMEOUT_S": "2.5", "MEMORY_EMBEDDING_QUERY_RETRIES": "0"})
    assert tuned.query_timeout_s == 2.5 and tuned.query_max_retries == 0


def test_empty_key_env_sends_no_key_even_if_fireworks_key_is_set(server, monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-should-not-leak")
    settings = EmbeddingSettings.from_env({"MEMORY_EMBEDDING_BASE_URL": server.url, "MEMORY_EMBEDDING_DIM": "4",
                                           "MEMORY_EMBEDDING_API_KEY_ENV": ""})
    OpenAICompatibleEmbeddings(settings, _sleep=lambda _s: None).embed_query("x")
    assert server.requests[0]["auth"] is None


def test_missing_redactor_preserves_legacy_requests_and_vector_identity(server, monkeypatch):
    original_import = builtins.__import__

    def without_anon_core(name, *args, **kwargs):
        if name == "anon_core.engine":
            raise ModuleNotFoundError("No module named 'anon_core'", name="anon_core")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_anon_core)
    monkeypatch.setattr("src.store_v2.embedding_privacy.engine_version", lambda: "not-installed")
    email = "utente@example.test"
    client = _client(server, query_prefix="Q: ", max_chars=64)
    assert client.version_config() == {"query_prefix": "Q: ", "max_chars": 64}
    assert client.embed_documents([email, ""]) == [[1.0] * 4, [2.0] * 4]
    assert client.embed_query(email) == [1.0] * 4
    assert [r["body"]["input"] for r in server.requests] == [[email, " "], ["Q: " + email]]


def test_installed_but_broken_redactor_never_calls_provider(server, monkeypatch):
    monkeypatch.setitem(sys.modules, "anon_core.engine", None)
    client = _client(server)
    with pytest.raises(EmbeddingError, match="redactor unavailable"):
        client.embed_documents(["private document", " "])
    with pytest.raises(EmbeddingError, match="redactor unavailable"):
        client.embed_query("private query")
    assert server.requests == []


def test_redaction_failure_does_not_send_or_echo_a_partial_batch(server, local_engine):
    sensitive = "synthetic input that must not appear in an error"

    def redact(text, mapping):
        if text == sensitive:
            raise RuntimeError(text)
        return ("anonymized", None)

    local_engine.anonymize_text = redact
    with pytest.raises(EmbeddingError, match="redaction failed") as info:
        _client(server).embed_documents(["first", sensitive])
    assert sensitive not in str(info.value)
    assert server.requests == []


def test_secrets_and_verification_findings_are_withheld(server, local_engine):
    local_engine.verify = lambda texts, mapping: ["uncertain residual text"]
    _client(server).embed_documents([
        "-----BEGIN PRIVATE KEY-----\nfake-body-for-unit-test\n-----END PRIVATE KEY-----",
        "synthetic PII not removed",
    ])
    assert server.requests[0]["body"]["input"] == [WITHHELD, WITHHELD]


def test_document_and_query_redaction_before_truncation_and_retry(server, local_engine):
    email = "utente@example.test"
    placeholder = "[[EMAIL_1]]"

    def redact(text, mapping):
        if email not in text:
            return text, None
        label = mapping.placeholder_for("EMAIL", email)
        assert mapping.lookup("EMAIL", 1).value == email
        return text.replace(email, label), None

    local_engine.anonymize_text = redact
    client = _client(server, max_chars=21, query_prefix="Q: ")
    assert client.version_config()["redaction_policy"]
    server.script = [429]
    client.embed_documents(["x" * 10 + email, email])
    client.embed_query(email)
    assert [r["body"]["input"] for r in server.requests] == [
        ["x" * 10 + placeholder, placeholder],
        ["x" * 10 + placeholder, placeholder],
        ["Q: " + placeholder],
    ]


def test_runtime_note_and_recall_use_compiled_anon_core(tmp_path):
    pytest.importorskip("anon_core.engine")
    server = FakeServer()
    runtime = None
    try:
        runtime = build_runtime(RuntimeSettings(
            store_path=tmp_path / "memory.db", use_sqlite_vec=False,
            embedding=EmbeddingSettings(base_url=server.url, dim=4, api_key_env=""),
        ))
        runtime.store.ensure_project(PROJECT)
        email = "mario.rossi@example.test"
        note = f"Guida del progetto: contatto tecnico {email}"
        saved = tools_v2.call(runtime.service, "memory.note", {"project_id": PROJECT, "content": note})
        assert not saved.isError and server.requests == []
        assert runtime.indexer.run_once().embedded == 1
        query = {"project_id": PROJECT, "query": f"Guida per {email}"}
        recalled = tools_v2.call(runtime.service, "memory.recall", query)
        assert not recalled.isError
        assert [len(r["body"]["input"]) for r in server.requests] == [1, 1]
        for request in server.requests:
            sent = request["body"]["input"][0]
            assert email not in sent and "Guida" in sent and "EMAIL" in sent
        # The provider is protected; existing local recall/storage semantics are intact.
        get = tools_v2.call(runtime.service, "memory.get", {"id": saved.structuredContent["id"]})
        assert note == get.structuredContent["item"]["content"]
    finally:
        if runtime is not None:
            runtime.close()
        server.close()


# -- a deterministic "semantic" client: words map to concepts ---------------------

CONCEPTS = {
    "database": 0, "postgresql": 0, "db": 0, "dati": 0, "archivio": 0,
    "notifiche": 1, "ntfy": 1, "avvisi": 1, "alert": 1, "urgenti": 1,
    "backup": 2, "salvataggio": 2, "copia": 2,
    "timeout": 3, "lento": 3, "scade": 3,
}


class ConceptClient:
    provider, model, dim = "fake", "concepts", 4

    def __init__(self):
        self.fail = False
        self.calls = 0

    def version_config(self):
        return {}

    def _embed(self, text):
        vector = [0.0] * self.dim
        for word in text.lower().replace("?", " ").replace(".", " ").split():
            if word in CONCEPTS:
                vector[CONCEPTS[word]] += 1.0
        vector[-1] += 0.01  # never a zero vector
        return vector

    def embed_documents(self, texts):
        self.calls += 1
        if self.fail:
            raise EmbeddingError("provider down")
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        if self.fail:
            raise EmbeddingError("provider down")
        return self._embed(text)


def _audit():
    return AuditRecord(action="write_attempt", actor="test")


@pytest.fixture(params=[False, True], ids=["scan", "vec"])
def store(tmp_path, request):
    if request.param:
        pytest.importorskip("sqlite_vec")
    s = MemoryStore(tmp_path / "m.db", use_sqlite_vec=request.param)
    s.ensure_project(PROJECT)
    s.ensure_project("prj-b")
    s.ensure_project(GLOBAL_PROJECT)
    yield s
    s.close()


def _memory(store, statement, project=PROJECT, type="fact", **kw):
    memory_id, _ = store.add_memory(Memory(project_id=project, type=type, statement=statement, actor="t", **kw),
                                    audit=_audit())
    return memory_id


def test_indexer_embeds_queue_and_survives_provider_failure(store):
    ids = [_memory(store, f"Il sistema usa PostgreSQL numero {i}.") for i in range(5)]
    client = ConceptClient()
    client.fail = True
    indexer = EmbeddingIndexer(store, client, batch_size=2)
    outcome = indexer.run_once()
    assert outcome.embedded == 0 and outcome.remaining == 5 and "provider down" in outcome.error

    client.fail = False
    outcome = indexer.run_once(max_items=3)
    assert outcome.embedded == 3 and outcome.remaining == 2
    outcome = indexer.run_once()
    assert outcome.embedded == 2 and outcome.remaining == 0 and outcome.error is None
    assert store.active_embedding_version()["version_id"] == indexer.version_id
    assert len(ids) == 5


def test_indexer_skips_a_bad_item_and_keeps_the_queue_moving(store):
    bad = _memory(store, "zzz")  # ConceptsZero returns a zero vector for it
    good = [_memory(store, f"Il sistema usa PostgreSQL numero {i}.") for i in range(3)]

    class ConceptsZero(ConceptClient):
        def _embed(self, text):
            return [0.0] * self.dim if text.startswith("zzz") else super()._embed(text)

    indexer = EmbeddingIndexer(store, ConceptsZero(), batch_size=2)
    outcome = indexer.run_once()
    assert outcome.embedded == 3 and outcome.skipped == 1 and outcome.error is None
    assert outcome.remaining == 0  # the bad item is set aside, not retried in a loop
    assert indexer.run_once().embedded == 0
    assert store.missing_embeddings(indexer.version_id) == [("memory", bad, "zzz")]
    assert len(good) == 3


def test_indexer_skips_items_removed_after_queueing(store):
    memory_id = _memory(store, "Il sistema usa PostgreSQL.")
    indexer = EmbeddingIndexer(store, ConceptClient())
    store.missing_embeddings = lambda version_id, limit=100: [("episode", "gone", "testo")][:limit]
    outcome = indexer.run_once()
    assert outcome.skipped == 1 and outcome.error is None and memory_id


def test_indexer_loop_survives_unexpected_errors(store):
    import asyncio

    indexer = EmbeddingIndexer(store, ConceptClient())
    calls = []

    def flaky(**_kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("database is locked")
        raise asyncio.CancelledError

    indexer.run_once = flaky

    async def main():
        await indexer.run_forever(interval_s=0.01)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main())
    assert len(calls) == 2  # the first error did not end the loop


def test_indexer_requeues_everything_on_provider_change(store):
    _memory(store, "Il sistema usa PostgreSQL.")
    EmbeddingIndexer(store, ConceptClient()).run_once()

    class Other(ConceptClient):
        model = "concepts-v2"

    other = EmbeddingIndexer(store, Other())
    assert other.run_once().embedded == 1


def test_indexer_never_sends_encrypted_v1_memories(store):
    _memory(store, "gAAAAB-ciphertext", tags=["v1-encrypted"])
    _memory(store, "Il sistema usa PostgreSQL.")
    client = ConceptClient()
    assert EmbeddingIndexer(store, client).run_once().embedded == 1


@pytest.fixture
def corpus(store):
    client = ConceptClient()
    ids = {
        "db": _memory(store, "Il sistema usa PostgreSQL 16 per la fatturazione."),
        "ticket": _memory(store, "Il bug TS-4471 nasce dal pool di connessioni.", type="lesson", why="pool troppo piccolo"),
        "ntfy": _memory(store, "Le notifiche urgenti passano da ntfy.", type="decision", why="self-hosted"),
        "old": _memory(store, "Gli avvisi urgenti passavano da email."),
        "other": _memory(store, "Il progetto B usa PostgreSQL 15.", project="prj-b"),
        "global": _memory(store, "Le dipendenze devono avere almeno 45 giorni.", project=GLOBAL_PROJECT),
    }
    store.supersede(ids["old"], audit=AuditRecord(action="invalidate", actor="t"), replacement_id=ids["ntfy"])
    episode_id = store.add_episode(Episode(project_id=PROJECT, event_type="observation", agent_id="t",
                                           content="Il job notturno scade per timeout."), audit=_audit())
    ids["episode"] = episode_id
    EmbeddingIndexer(store, client).run_once()
    return client, ids


def test_identifier_found_by_text(store, corpus):
    client, ids = corpus
    result = HybridRetriever(store, client).recall("TS-4471", [PROJECT])
    assert result.mode == "hybrid" and result.items[0].id == ids["ticket"]
    assert "text" in result.items[0].matched_by


def test_paraphrase_found_by_vector_only(store, corpus):
    client, ids = corpus
    query = "dove finiscono gli alert?"  # no word in common with the stored memory
    assert all(hit.id != ids["ntfy"] for hit in store.search_text(query, [PROJECT]))
    result = HybridRetriever(store, client).recall(query, [PROJECT])
    assert result.items[0].id == ids["ntfy"] and result.items[0].matched_by == ["vector"]
    assert "Why: self-hosted" in result.items[0].text


def test_agreement_of_both_rankings_wins(store, corpus):
    client, ids = corpus
    result = HybridRetriever(store, client).recall("quale database usa la fatturazione PostgreSQL", [PROJECT])
    assert result.items[0].id == ids["db"] and result.items[0].matched_by == ["text", "vector"]


def test_scoping_closed_and_global(store, corpus):
    client, ids = corpus
    retriever = HybridRetriever(store, client)
    found = {item.id for item in retriever.recall("PostgreSQL avvisi urgenti dipendenze", [PROJECT], limit=20).items}
    assert ids["other"] not in found and ids["old"] not in found and ids["global"] in found
    history = {item.id for item in retriever.recall("avvisi urgenti", [PROJECT], include_closed=True, limit=20).items}
    assert ids["old"] in history
    without_global = retriever.recall("dipendenze 45 giorni", [PROJECT], include_global=False, limit=20)
    assert ids["global"] not in {item.id for item in without_global.items}


def test_episodes_and_kinds(store, corpus):
    client, ids = corpus
    retriever = HybridRetriever(store, client)
    assert retriever.recall("il job è lento", [PROJECT]).items[0].id == ids["episode"]
    only_memories = retriever.recall("il job è lento", [PROJECT], kinds=("memory",))
    assert ids["episode"] not in {item.id for item in only_memories.items}


def test_budget_and_limit(store, corpus):
    client, ids = corpus
    retriever = HybridRetriever(store, client)
    tight = retriever.recall("PostgreSQL notifiche dipendenze timeout", [PROJECT], budget_chars=60)
    assert len(tight.items) == 1 and tight.truncated and tight.used_chars == len(tight.items[0].text)
    limited = retriever.recall("PostgreSQL notifiche dipendenze timeout", [PROJECT], limit=2)
    assert len(limited.items) == 2 and limited.truncated


def test_degrades_to_text_when_provider_fails_or_is_missing(store, corpus):
    client, ids = corpus
    client.fail = True
    result = HybridRetriever(store, client).recall("TS-4471", [PROJECT])
    assert result.mode == "text" and "provider down" in result.degraded
    assert result.items[0].id == ids["ticket"]
    plain = HybridRetriever(store).recall("TS-4471", [PROJECT])
    assert plain.mode == "text" and plain.degraded and plain.items[0].id == ids["ticket"]


def test_vector_search_pauses_after_a_provider_failure(store, corpus):
    client, ids = corpus
    now = [100.0]
    queries = []
    original = client.embed_query

    def counting(text):
        queries.append(text)
        return original(text)

    client.embed_query = counting
    retriever = HybridRetriever(store, client, pause_after_failure_s=30, clock=lambda: now[0])
    client.fail = True
    assert "provider down" in retriever.recall("TS-4471", [PROJECT]).degraded
    client.fail = False
    paused = retriever.recall("TS-4471", [PROJECT])
    assert paused.mode == "text" and "paused" in paused.degraded and paused.items[0].id == ids["ticket"]
    assert len(queries) == 1  # the provider was not called again during the pause
    now[0] += 31
    assert retriever.recall("TS-4471", [PROJECT]).mode == "hybrid"
    assert len(queries) == 2


def test_unembedded_items_still_found_by_text(store, corpus):
    client, ids = corpus
    fresh = _memory(store, "Il ticket TS-9001 riguarda il salvataggio notturno.")
    result = HybridRetriever(store, client).recall("TS-9001", [PROJECT])
    assert result.items[0].id == fresh and result.items[0].matched_by == ["text"]


def test_similarity_is_reported_and_unknown_without_a_vector(store, corpus):
    client, ids = corpus
    result = HybridRetriever(store, client).recall("quale database", [PROJECT])
    by_id = {item.id: item for item in result.items}
    assert by_id[ids["db"]].similarity == pytest.approx(1.0, abs=0.01) == result.best_similarity
    _memory(store, "ZZ-9 appena salvata")  # no vector yet
    fresh = HybridRetriever(store, client).recall("ZZ-9", [PROJECT], limit=20)
    assert any(item.similarity is None for item in fresh.items)
    client.fail = True
    degraded = HybridRetriever(store, client).recall("ZZ-9", [PROJECT])
    assert degraded.items and degraded.best_similarity is None
