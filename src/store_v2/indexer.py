"""Background embedding of new items.

Writes never wait for the provider: a note or memory is stored and searchable by text
at once, and gets its vector when the indexer reaches it. If the provider is down the
items stay queued and the next pass retries them; nothing is lost.

When the configured provider, model, dimension or query instruction changes, a new
embedding version becomes active and every item is queued again (the old vectors stay
until the new version is complete, then can be dropped).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

from .embeddings import EmbeddingClient, EmbeddingError
from .store import MemoryStore, NotFoundError, StoreError

log = logging.getLogger(__name__)


@dataclass
class IndexPass:
    embedded: int = 0
    failed: int = 0  # items the provider could not embed in this pass (they stay queued)
    skipped: int = 0  # items set aside because of the item itself (zero vector, deleted meanwhile)
    remaining: int = 0
    error: Optional[str] = None  # provider failure: the caller backs off


class EmbeddingIndexer:
    def __init__(self, store: MemoryStore, client: EmbeddingClient, *, batch_size: int = 64):
        self.store = store
        self.client = client
        self.batch_size = batch_size
        self.version_id = store.register_embedding_version(
            provider=client.provider, model=client.model, dim=client.dim, config=client.version_config(),
        )
        # Items whose vector cannot be stored (e.g. the provider returns a zero vector for
        # them). Kept out of later passes of this process so one bad item cannot stall the
        # queue; a restart tries them again. They stay searchable by text.
        self._skipped: set[tuple[str, str]] = set()

    def _next_batch(self, limit: int) -> list[tuple[str, str, str]]:
        rows = self.store.missing_embeddings(self.version_id, limit=limit + len(self._skipped))
        return [row for row in rows if (row[0], row[1]) not in self._skipped][:limit]

    def run_once(self, *, max_items: Optional[int] = None) -> IndexPass:
        """Embed queued items until the queue is empty, max_items is reached or the provider fails."""

        result = IndexPass()
        while max_items is None or result.embedded < max_items:
            limit = self.batch_size if max_items is None else min(self.batch_size, max_items - result.embedded)
            batch = self._next_batch(limit)
            if not batch:
                break
            try:
                vectors = self.client.embed_documents([text for _, _, text in batch])
            except EmbeddingError as exc:
                result.failed += len(batch)
                result.error = str(exc)
                log.warning("embedding pass stopped: %s", exc)
                break
            for (kind, item_id, _), vector in zip(batch, vectors):
                try:
                    self.store.put_embedding(kind, item_id, self.version_id, vector)
                    result.embedded += 1
                except NotFoundError:  # expired or removed after it was queued: nothing to embed
                    result.skipped += 1
                except (StoreError, ValueError) as exc:  # e.g. a zero vector
                    self._skipped.add((kind, item_id))
                    result.skipped += 1
                    log.warning("embedding of %s %s skipped: %s", kind, item_id, exc)
            if len(batch) < limit:
                break
        result.remaining = len(self._next_batch(1000))
        return result

    async def run_forever(self, *, interval_s: float = 5.0, idle_interval_s: float = 30.0) -> None:
        """Keep the index current. Backs off while the provider is failing; never stops on an error."""

        backoff = interval_s
        while True:
            try:
                outcome = await asyncio.to_thread(self.run_once)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # e.g. the database is locked: retry later, keep the loop alive
                log.exception("embedding pass failed")
                outcome = IndexPass(error=f"{type(exc).__name__}: {exc}")
            if outcome.error:
                backoff = min(backoff * 2, 600.0)
            else:
                backoff = interval_s
            await asyncio.sleep(backoff if outcome.error or outcome.remaining else idle_interval_s)
