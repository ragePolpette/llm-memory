"""Measure abstention of v2 recall: does it return nothing when memory has no answer?

    python -m eval.abstention.run            # text only, no network
    python -m eval.abstention.run --hybrid   # with the provider set in MEMORY_EMBEDDING_*

Retrieval only: it does not measure whether an agent reading the items says "I don't know".

abstained      unanswerable questions where recall returned no item (higher is better)
false_abstain  answerable questions where recall returned no item (lower is better)
leaks          questions where an item of another project came back (must be 0)
recall         answerable questions whose expected item is in the first k
AUC            how well a score separates answerable from unanswerable questions, as the
               probability that an answerable one scores higher (0.5 = no signal). A cut-off
               can only work for a score whose AUC is well above 0.5.
"""

from __future__ import annotations

import argparse
import collections
import sys
import tempfile
from pathlib import Path

from src.store_v2.embeddings import EmbeddingSettings, OpenAICompatibleEmbeddings
from src.store_v2.indexer import EmbeddingIndexer
from src.store_v2.retrieval import HybridRetriever
from src.store_v2.store import AuditRecord, Memory, MemoryStore

from . import cases, holdout

SETS = {"cases": (cases, "faro"), "holdout": (holdout, "orto")}


def build_store(path: Path, memories: list = cases.MEMORIES) -> MemoryStore:
    store = MemoryStore(path, use_sqlite_vec="auto")
    for project in sorted({m[1] for m in memories} | {"__global__"}):
        store.ensure_project(project)
    for item_id, project, kind, statement, why in memories:
        store.add_memory(
            Memory(id=item_id, project_id=project, type=kind, statement=statement, why=why, actor="eval"),
            audit=AuditRecord(action="write_attempt", actor="eval"),
        )
    return store


def auc(positive: list[float], negative: list[float]) -> float:
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def evaluate(store: MemoryStore, retriever: HybridRetriever, data=cases,
             project: str = "faro", k: int = 5) -> dict:
    by_category = collections.defaultdict(lambda: {"n": 0, "empty": 0})
    scores: dict[str, dict[bool, list[float]]] = {
        "rrf": {True: [], False: []}, "bm25": {True: [], False: []},
        "cosine": {True: [], False: []},
    }
    cosine_by_category = collections.defaultdict(list)
    bm25_by_category = collections.defaultdict(list)
    leaks, hits = [], 0
    owner = {m[0]: m[1] for m in data.MEMORIES}
    for qid, category, question, expected, forbidden in data.QUESTIONS:
        result = retriever.recall(question, [project], limit=k)
        if result.degraded and retriever.client is not None:
            raise RuntimeError(result.degraded)
        top = [item.id for item in result.items]
        stats = by_category[category]
        stats["n"] += 1
        stats["empty"] += not top
        if set(top) & set(forbidden) or any(owner[i] != project for i in top):
            leaks.append(qid)
        hits += bool(set(top) & set(expected))
        answerable = bool(expected)
        if result.best_similarity is not None:
            scores["cosine"][answerable].append(result.best_similarity)
            cosine_by_category[category].append(result.best_similarity)
        scores["rrf"][answerable].append(result.items[0].score if result.items else 0.0)
        text = store.search_text(question, [project, "__global__"], limit=1)
        bm25 = text[0].score if text else 0.0
        scores["bm25"][answerable].append(bm25)
        if not answerable:
            bm25_by_category[category].append(bm25)

    answerable = by_category["answerable"]
    unanswerable = [v for c, v in by_category.items() if c != "answerable"]
    n_un = sum(v["n"] for v in unanswerable)
    report = {
        "abstained": sum(v["empty"] for v in unanswerable) / n_un,
        "false_abstain": answerable["empty"] / answerable["n"],
        "recall": hits / answerable["n"],
        "leaks": leaks,
        "auc_rrf": auc(scores["rrf"][True], scores["rrf"][False]),
        "auc_bm25": auc(scores["bm25"][True], scores["bm25"][False]),
        "auc_bm25_by_category": {
            c: round(auc(scores["bm25"][True], v), 2) for c, v in bm25_by_category.items()
        },
        "by_category": {c: f"{v['empty']}/{v['n']}" for c, v in by_category.items()},
    }
    if scores["cosine"][True]:
        report["auc_cosine"] = auc(scores["cosine"][True], scores["cosine"][False])
        report["cosine_range"] = {c: (min(v), max(v)) for c, v in cosine_by_category.items()}
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--set", choices=sorted(SETS), default="cases")
    parser.add_argument("--min-similarity", type=float)
    args = parser.parse_args(argv)
    data, project = SETS[args.set]
    with tempfile.TemporaryDirectory() as folder:
        store = build_store(Path(folder) / "eval.db", data.MEMORIES)
        client = None
        if args.hybrid:
            client = OpenAICompatibleEmbeddings(EmbeddingSettings.from_env())
            outcome = EmbeddingIndexer(store, client).run_once()
            if outcome.error or outcome.remaining:
                sys.exit(f"indexing incomplete: {outcome.error}")
        retriever = HybridRetriever(store, client, min_similarity=args.min_similarity)
        report = evaluate(store, retriever, data, project, args.k)
        store.close()
    print("mode:", "hybrid" if args.hybrid else "text only")
    for key, value in report.items():
        print(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
