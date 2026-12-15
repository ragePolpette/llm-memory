"""Hybrid recall: BM25 and vector search fused with Reciprocal Rank Fusion.

BM25 catches exact identifiers (ticket ids, config keys, error codes); vectors catch
paraphrases and the other language. RRF merges the two rankings by rank only, so the
two score scales never need calibrating against each other.

Recall degrades instead of failing: with no provider, an unreachable provider, or a
query vector of the wrong version, it answers from text alone and says so. After a
provider failure, vector search pauses for a short while, so the following recalls
answer at once instead of each waiting for the provider to time out again.

Fused scores carry no confidence: something always ranks first, even when memory has no
answer. So every item also reports its cosine similarity to the query, as a hint. Deciding that
nothing answers the question is up to the caller: similarity cannot tell a note that
answers from one on the same subject that does not.

The answer is cut to a character budget, so a caller can bound what lands in its
context window without knowing how long each item is.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .embeddings import EmbeddingClient, EmbeddingError
from .schema import GLOBAL_PROJECT
from .store import MemoryStore

log = logging.getLogger(__name__)

RRF_K = 60  # the constant from Cormack et al. (2009); rankings this short are not sensitive to it


@dataclass
class RecallItem:
    kind: str
    id: str
    project_id: str
    score: float
    matched_by: list[str]
    text: str
    item: dict
    similarity: Optional[float] = None  # cosine with the query; None when found by text only
    clipped: bool = False  # the text was cut to max_item_chars


@dataclass
class RecallResult:
    items: list[RecallItem] = field(default_factory=list)
    mode: str = "hybrid"  # "hybrid" | "text" | "vector"
    degraded: Optional[str] = None
    truncated: bool = False
    used_chars: int = 0
    best_similarity: Optional[float] = None


def render(item: dict) -> str:
    """The text a caller reads for one item."""

    if item["kind"] == "episode":
        parts = [item["content"], item.get("context") or ""]
    else:
        parts = [item["statement"]]
        if item.get("why"):
            parts.append(f"Why: {item['why']}")
        if item.get("how"):
            parts.append(f"How: {item['how']}")
    return "\n".join(part for part in parts if part)


class HybridRetriever:
    def __init__(self, store: MemoryStore, client: Optional[EmbeddingClient] = None, *,
                 candidates: int = 50, rrf_k: int = RRF_K, pause_after_failure_s: float = 30.0,
                 clock=time.monotonic):
        self.store = store
        self.client = client
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.pause_after_failure_s = pause_after_failure_s
        self._clock = clock
        self._paused_until = 0.0
        self._last_error = ""
        self._version_id: Optional[str] = None
        if client is not None:
            self._version_id = store.register_embedding_version(
                provider=client.provider, model=client.model, dim=client.dim, config=client.version_config(),
                activate=False,
            )

    def recall(self, query: str, project_ids: Iterable[str], *, include_global: bool = True,
               kinds: Iterable[str] = ("memory", "episode"), include_closed: bool = False,
               limit: int = 10, budget_chars: Optional[int] = None,
               max_item_chars: Optional[int] = None) -> RecallResult:
        projects = list(dict.fromkeys(project_ids))
        if include_global and GLOBAL_PROJECT not in projects:
            projects.append(GLOBAL_PROJECT)
        kinds = tuple(kinds)
        result = RecallResult()

        rankings: dict[str, list[tuple[str, str, str]]] = {}
        text_hits = self.store.search_text(query, projects, kinds=kinds, include_closed=include_closed,
                                           limit=self.candidates)
        rankings["text"] = [(h.kind, h.id, h.project_id) for h in text_hits]
        similarities: dict[tuple[str, str], float] = {}

        now = self._clock()
        if self.client is None:
            result.degraded = "no embedding provider configured"
        elif now < self._paused_until:
            result.degraded = (f"vector search paused for {self._paused_until - now:.0f} s after a provider failure: "
                               f"{self._last_error}")
        else:
            try:
                vector = self.client.embed_query(query)
                vector_hits = self.store.search_vector(vector, projects, self._version_id, kinds=kinds,
                                                       include_closed=include_closed, limit=self.candidates)
                rankings["vector"] = [(h.kind, h.id, h.project_id) for h in vector_hits]
                similarities = {(h.kind, h.id): h.score for h in vector_hits}
            except EmbeddingError as exc:
                self._paused_until = self._clock() + self.pause_after_failure_s
                self._last_error = str(exc)
                result.degraded = f"vector search unavailable: {exc}"
                log.warning("recall fell back to text: %s", exc)
        result.mode = "hybrid" if len(rankings) == 2 else "text"
        if similarities:
            result.best_similarity = round(max(similarities.values()), 4)

        fused: dict[tuple[str, str], dict] = {}
        for name, ranking in rankings.items():
            for rank, (kind, item_id, project_id) in enumerate(ranking, start=1):
                entry = fused.setdefault((kind, item_id), {"project_id": project_id, "score": 0.0, "matched_by": []})
                entry["score"] += 1.0 / (self.rrf_k + rank)
                entry["matched_by"].append(name)
        ordered = sorted(fused.items(), key=lambda kv: kv[1]["score"], reverse=True)

        for (kind, item_id), meta in ordered:
            if len(result.items) >= limit:
                result.truncated = True
                break
            item = self.store.get_memory(item_id) if kind == "memory" else self.store.get_episode(item_id)
            if item is None:  # removed between search and fetch
                continue
            text = render(item)
            clipped = max_item_chars is not None and len(text) > max_item_chars
            if clipped:
                text = text[:max_item_chars].rstrip() + " […]"
            if budget_chars is not None and result.items and result.used_chars + len(text) > budget_chars:
                # a shorter item further down may still fit: skip this one instead of stopping
                result.truncated = True
                continue
            result.items.append(RecallItem(kind, item_id, meta["project_id"], round(meta["score"], 6),
                                           meta["matched_by"], text, item,
                                           round(similarities[(kind, item_id)], 4)
                                           if (kind, item_id) in similarities else None, clipped))
            result.used_chars += len(text)
        return result
