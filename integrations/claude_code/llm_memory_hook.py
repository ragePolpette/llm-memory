#!/usr/bin/env python3
"""Claude Code hooks that bring llm-memory to the model instead of waiting for it to ask.

    python llm_memory_hook.py session-start   SessionStart: one line per key memory of the project
    python llm_memory_hook.py user-prompt     UserPromptSubmit: memories that match the prompt
    python llm_memory_hook.py pre-edit        PreToolUse (Edit, Write): rules that apply to the file

Claude Code gives each hook a JSON object on stdin; the hook answers with JSON on stdout
(`hookSpecificOutput.additionalContext`). It talks to the server's POST /api/tool/<name>
(same bearer token as /mcp, LLM_MEMORY_API_TOKEN) and never gets in the way: any error, a
server that is down or a slow answer ends with exit 0 and no output, so a session is never
blocked by memory. Set LLM_MEMORY_HOOK_DEBUG=1 to append what went wrong to a log file in the
temp directory. The pre-edit hook gives no permissionDecision: it adds context and nothing else.

Configuration: ~/.claude/llm-memory-hooks.json, or the file named by LLM_MEMORY_HOOKS_CONFIG
(see hooks.example.json). Standard library only.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import urllib.request
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Optional

DEFAULTS = {"url": "http://127.0.0.1:8767", "agent_id": "claude-code", "min_similarity": 0.5,
            "timeout_s": 3.0, "digest_limit": 60, "digest_chars": 8000, "min_prompt_chars": 25,
            "recall_limit": 4, "recall_chars": 3200, "item_chars": 800, "projects": []}
EDIT_TOOLS = {"Edit", "Write"}


def load_config() -> dict:
    path = Path(os.environ.get("LLM_MEMORY_HOOKS_CONFIG") or Path.home() / ".claude" / "llm-memory-hooks.json")
    config = dict(DEFAULTS)
    if path.is_file():
        config.update(json.loads(path.read_text(encoding="utf-8")))
    return config


# -- which project a path belongs to --------------------------------------------------


def _parts(path: str) -> list[str]:
    return [part for part in path.replace("\\", "/").split("/") if part]


def resolve_project(path: str, projects: list[dict]) -> Optional[tuple[str, int]]:
    """(project_id, number of leading path parts of its root) for the best root containing `path`.

    A root may use * inside a segment (C:/work/App-* covers every worktree). The deeper root wins;
    at equal depth a root without wildcards beats one with.
    """

    parts = _parts(path)
    best: Optional[tuple[tuple[int, int], str, int]] = None
    for entry in projects:
        root = _parts(entry["root"])
        if not root or len(root) > len(parts):
            continue
        if all(fnmatchcase(have.lower(), want.lower()) for have, want in zip(parts, root)):
            score = (len(root), 0 if any("*" in segment or "?" in segment for segment in root) else 1)
            if best is None or score > best[0]:
                best = (score, entry["project_id"], len(root))
    return (best[1], best[2]) if best else None


def relative_path(path: str, depth: int) -> str:
    return "/".join(_parts(path)[depth:])


# -- talking to the server ----------------------------------------------------------------


def call_tool(config: dict, name: str, arguments: dict) -> Optional[dict]:
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("LLM_MEMORY_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = json.dumps({**arguments, "agent_id": config["agent_id"]}).encode("utf-8")
    request = urllib.request.Request(f"{config['url'].rstrip('/')}/api/tool/{name}", body, headers, method="POST")
    with urllib.request.urlopen(request, timeout=config["timeout_s"]) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload if payload.get("ok") else None


# -- what was already shown in this session ------------------------------------------------


def _state_path(session_id: str) -> Path:
    safe = "".join(ch for ch in session_id if ch.isalnum() or ch in "-_")[:64] or "none"
    return Path(tempfile.gettempdir()) / f"llm-memory-hook-{safe}.json"


def seen_ids(session_id: str) -> set[str]:
    try:
        return set(json.loads(_state_path(session_id).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return set()


def remember(session_id: str, ids: set[str]) -> None:
    try:
        _state_path(session_id).write_text(json.dumps(sorted(ids)), encoding="utf-8")
    except OSError:
        pass


# -- the three hooks ------------------------------------------------------------------------


def _answer(event: str, text: str) -> dict:
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + " […]"


def session_start(data: dict, config: dict) -> Optional[dict]:
    found = resolve_project(data.get("cwd") or "", config["projects"])
    if not found:
        return None
    digest = call_tool(config, "memory.digest", {"project_id": found[0], "limit": config["digest_limit"],
                                                 "budget_chars": config["digest_chars"]})
    if not digest or not digest["items"]:
        return None
    note = ("\nBefore you edit a file or choose an approach, these are rules and decisions already made. "
            "The server also hands you the ones that match a file or a request as you work.")
    return _answer("SessionStart", digest["text"] + note)


def user_prompt(data: dict, config: dict) -> Optional[dict]:
    prompt = (data.get("prompt") or "").strip()
    found = resolve_project(data.get("cwd") or "", config["projects"])
    if not found or len(prompt) < config["min_prompt_chars"] or prompt.startswith("/"):
        return None
    result = call_tool(config, "memory.recall", {
        "project_id": found[0], "query": prompt[:500], "limit": config["recall_limit"],
        "budget_chars": config["recall_chars"], "max_item_chars": config["item_chars"]})
    if not result:
        return None
    session = data.get("session_id") or ""
    shown = seen_ids(session)
    fresh = [item for item in result["items"] if item["id"] not in shown
             and (item.get("similarity") or 0) >= config["min_similarity"]]
    if not fresh:
        return None
    remember(session, shown | {item["id"] for item in fresh})
    lines = [f"- {item['id'][:8]} {item.get('type') or item['kind']}"
             f"{'/' + item['impact'] if item.get('impact') else ''} ({item['similarity']:.2f}): "
             f"{_clip(item['text'], config['item_chars'])}" for item in fresh]
    return _answer("UserPromptSubmit", "llm-memory: possibly relevant to this request (memory.get <id> reads one in "
                   "full; ignore what does not apply):\n" + "\n".join(lines))


def pre_edit(data: dict, config: dict) -> Optional[dict]:
    if data.get("tool_name") not in EDIT_TOOLS:
        return None
    file_path = (data.get("tool_input") or {}).get("file_path")
    if not file_path:
        return None
    found = resolve_project(file_path, config["projects"])
    if not found:
        return None
    relative = relative_path(file_path, found[1])
    result = call_tool(config, "memory.for_files", {"project_id": found[0], "paths": [relative], "limit": 10})
    if not result:
        return None
    session = data.get("session_id") or ""
    shown = seen_ids(session)
    fresh = [item for item in result["items"] if item["id"] not in shown]
    if not fresh:
        return None
    remember(session, shown | {item["id"] for item in fresh})
    lines = [f"- {item['id'][:8]} {item['type']}: {_clip(item['statement'], 800)}" for item in fresh]
    return _answer("PreToolUse", f"llm-memory: rules that apply to {relative}:\n" + "\n".join(lines))


HANDLERS = {"session-start": session_start, "user-prompt": user_prompt, "pre-edit": pre_edit}


def main(argv: Optional[list[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        for stream in (sys.stdin, sys.stdout):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
        handler = HANDLERS.get(argv[0]) if argv else None
        if handler is None:
            return 0
        answer = handler(json.loads(sys.stdin.read() or "{}"), load_config())
        if answer:
            sys.stdout.write(json.dumps(answer, ensure_ascii=True))
    except Exception as exc:  # a hook must never block the session
        if os.environ.get("LLM_MEMORY_HOOK_DEBUG"):
            with open(Path(tempfile.gettempdir()) / "llm-memory-hook.log", "a", encoding="utf-8") as log:
                log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {argv[:1]} {type(exc).__name__}: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
