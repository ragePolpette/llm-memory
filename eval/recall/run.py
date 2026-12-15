"""Recall quality against a running llm-memory server, with questions you actually ask.

    python -m eval.recall.run --url http://127.0.0.1:8767/mcp --cases my-cases.json

Each case is a project, a question phrased the way an agent or a person would ask it (not the
words of the memory), and `expect`: substrings, any of which should appear in the text of the
memory that answers it. The report gives hit@1, hit@3, hit@limit and the mean reciprocal rank,
how many items and characters each recall returned, and the misses with the best similarity seen.

Keep your cases outside the repository: they quote your own memories. `cases.example.json`
shows the format. The server needs no token on loopback; otherwise set LLM_MEMORY_API_TOKEN.
Recalls are real: they refresh `last_used_at` of what they return. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from typing import Optional

AGENT = "eval-recall"


def rank_of(items: list[dict], expect: list[str]) -> Optional[int]:
    """1-based position of the first item whose text contains any expected substring, or None."""

    needles = [needle.lower() for needle in expect]
    for position, item in enumerate(items, start=1):
        text = str(item.get("text", "")).lower()
        if any(needle in text for needle in needles):
            return position
    return None


def summarize(rows: list[dict], limit: int) -> dict:
    ranks = [row["rank"] for row in rows]
    n = len(rows) or 1
    return {
        "cases": len(rows),
        "hit@1": sum(1 for rank in ranks if rank == 1) / n,
        "hit@3": sum(1 for rank in ranks if rank is not None and rank <= 3) / n,
        f"hit@{limit}": sum(1 for rank in ranks if rank is not None) / n,
        "mrr": sum(1 / rank for rank in ranks if rank) / n,
        "mean_items": sum(row["items"] for row in rows) / n,
        "mean_chars": sum(row["chars"] for row in rows) / n,
    }


class Client:
    def __init__(self, url: str, token: Optional[str] = None):
        self.url, self.token, self.session, self._id = url, token, None, 0

    def _post(self, body: dict) -> Optional[dict]:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self.session:
            headers["mcp-session-id"] = self.session
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers, method="POST")
        with urllib.request.urlopen(request, timeout=60) as response:
            self.session = response.headers.get("mcp-session-id") or self.session
            raw = response.read().decode("utf-8")
        if not raw.strip():
            return None
        data = next((line[5:].strip() for line in raw.splitlines() if line.startswith("data:")), raw)
        return json.loads(data)

    def start(self) -> None:
        self._id += 1
        self._post({"jsonrpc": "2.0", "id": self._id, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": AGENT, "version": "1"}}})
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def call(self, tool: str, arguments: dict) -> dict:
        self._id += 1
        reply = self._post({"jsonrpc": "2.0", "id": self._id, "method": "tools/call",
                            "params": {"name": tool, "arguments": arguments}})
        return json.loads(reply["result"]["content"][0]["text"])


def run(client: Client, cases: list[dict], *, limit: int, budget: int, max_item_chars: Optional[int]) -> list[dict]:
    rows = []
    for case in cases:
        arguments = {"project_id": case["project_id"], "query": case["query"], "limit": limit,
                     "budget_chars": budget, "agent_id": AGENT}
        if max_item_chars is not None:
            arguments["max_item_chars"] = max_item_chars
        answer = client.call("memory.recall", arguments)
        items = answer.get("items", [])
        rows.append({"query": case["query"], "rank": rank_of(items, case["expect"]), "items": len(items),
                     "chars": sum(len(item.get("text", "")) for item in items),
                     "best_similarity": max((i["similarity"] for i in items if i.get("similarity") is not None),
                                            default=None),
                     "mode": answer.get("mode"), "degraded": answer.get("degraded")})
    return rows


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8767/mcp")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--budget", type=int, default=12000)
    parser.add_argument("--max-item-chars", type=int, default=None, help="omit to use the server default")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    with open(args.cases, encoding="utf-8") as handle:
        cases = json.load(handle)
    client = Client(args.url, os.environ.get("LLM_MEMORY_API_TOKEN"))
    client.start()
    rows = run(client, cases, limit=args.limit, budget=args.budget, max_item_chars=args.max_item_chars)
    summary = summarize(rows, args.limit)
    if args.json:
        print(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2))
        return 0
    for row in rows:
        mark = "hit " if row["rank"] else "MISS"
        similarity = "-" if row["best_similarity"] is None else f"{row['best_similarity']:.2f}"
        print(f"{mark} rank={row['rank'] or '-':<2} items={row['items']:<2} chars={row['chars']:<5} "
              f"sim={similarity:<5} {row['mode']}{' DEGRADED' if row['degraded'] else ''} | {row['query'][:70]}")
    print()
    print("  ".join(f"{key}={value:.2f}" if isinstance(value, float) else f"{key}={value}"
                    for key, value in summary.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
