"""The digest: one line per key memory, the index an agent reads before it asks anything.

A recall answers a question the agent already knows to ask. The digest lists what exists
(constraints and high-impact memories), so the agent sees a rule it would never have thought
to search for. Lines are short; `memory.get` returns the whole memory.
"""

from __future__ import annotations

import re
from typing import Optional

TITLE_CHARS = 240  # statements are long: their first clause is 198 characters at the median
LINE_CHARS = 300


def derive_title(statement: str, title: str = "") -> str:
    """The stored title, or the first clause of the statement cut at a word boundary."""

    if title.strip():
        return title.strip()
    first = re.split(r"(?<=[.;])\s", " ".join(statement.split()), maxsplit=1)[0].rstrip(".;")
    if len(first) <= TITLE_CHARS:
        return first
    cut = first[: TITLE_CHARS - 1].rsplit(" ", 1)[0]
    return (cut or first[: TITLE_CHARS - 1]) + "…"


def render_line(item: dict) -> str:
    kind = item["type"] + (f"/{item['impact']}" if item.get("impact") else "")
    paths = f" [{', '.join(item['paths'][:3])}{', …' if len(item['paths']) > 3 else ''}]" if item.get("paths") else ""
    scope = " (global)" if item.get("global") else ""
    line = f"- {item['id'][:8]} {kind}{scope}: {item['title']}{paths}"
    return line if len(line) <= LINE_CHARS else line[: LINE_CHARS - 1] + "…"


def render(project_id: str, items: list[dict], eligible: int, active: int, *, header_only: Optional[bool] = False) -> str:
    head = (f"llm-memory, project {project_id}: {len(items)} of {eligible} key memories shown "
            f"({active} active). memory.get <id8 or id> reads one in full; memory.recall searches the rest.")
    if header_only or not items:
        return head
    return head + "\n" + "\n".join(render_line(item) for item in items)
