"""The MCP tools of llm-memory v2.

    memory.note       raw episode: what happened, cheap, expires unless a memory cites it
    memory.save       structured memory: decision, lesson, fact, constraint, preference
    memory.supersede  close a memory that is no longer true
    memory.recall     hybrid search over memories and episodes, within a character budget
    memory.get        one memory or episode by id
    memory.list       latest notes of a kind, or memories of a type, without a query
    memory.projects   list or create projects
    memory.digest     one line per key memory (constraints, high impact): what exists, before any question
    memory.for_files  path-scoped memories for a set of repository files
    memory.claim      acquire or renew a temporary worktree claim
    memory.claims     inspect live claims for a project or worktree
    memory.release    release a claim held by the calling agent

Results are JSON. Errors come back as {"ok": false, "error": {code, message, details}}
with isError set, so the agent can read what to change and retry.

Every call logs one `memory.tool` event (tool, outcome, project, duration, counts), never
the content, the query or the arguments' values.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Callable

import structlog

from mcp.server import Server
from mcp.types import CallToolResult, TextContent, Tool

from src.store_v2.path_matching import MAX_FILES, MAX_GLOBS, MAX_PATH_LENGTH
from src.store_v2.service import Caller, MemoryServiceV2, ServiceError
from src.store_v2.store import MEMORY_TYPES

log = structlog.get_logger("llm_memory.tools")

_PROJECT = {"type": "string", "description": "Project id, e.g. 'yesod'. '__global__' holds rules valid everywhere."}
_AGENT = {"type": "string", "description": "Name of the calling agent or harness, e.g. 'claude-code'."}
_WORKTREE = {"type": "string", "maxLength": MAX_PATH_LENGTH,
             "description": "Shared worktree key agreed by the team, not an absolute machine path."}
_LIMIT = {"type": "integer", "minimum": 1, "maximum": 100, "default": 30}
_TTL = {"type": "integer", "minimum": 1, "maximum": 1440, "default": 60}
_PATHS = {"type": "string", "maxLength": MAX_PATH_LENGTH}
_TAGS = {"type": "array", "items": {"type": "string"}, "maxItems": 20}

TOOLS: list[Tool] = [
    Tool(
        name="memory.note",
        description=(
            "Record something that happened, as it happened: an error, a test result, an observation, a hint of a "
            "decision. Cheap and unfiltered; notes expire after about 60 days unless a saved memory cites them, so "
            "noting too much costs nothing durable. Never include secrets (keys, tokens, passwords): the write is "
            "rejected. Use memory.save instead for something that should guide future work."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "project_id": _PROJECT,
                "content": {"type": "string", "description": "What happened, in plain words (max 8000 chars)."},
                "event_type": {"type": "string", "description": "observation (default), error, test_run, "
                               "decision_hint, user_feedback, ..."},
                "context": {"type": "string", "description": "Where it happened: file, command, ticket."},
                "tags": _TAGS,
                "session_id": {"type": "string"},
                "metadata": {"type": "object", "description": "Structured fields for tools that read the note back."},
                "ttl_days": {"type": "integer", "minimum": 0, "maximum": 3650,
                             "description": "Days before the note expires (default 60). 0 keeps it for good: use it "
                             "only for records that must outlive the project's working memory."},
                "agent_id": _AGENT,
            },
            "required": ["project_id", "content"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.save",
        description=(
            "Save a memory that should guide future work on the project. type: decision (a choice made), lesson "
            "(something learned the hard way), fact (how things are), constraint (a hard limit), preference (how "
            "the user wants things). statement is one self-contained sentence. why is required for decisions and "
            "lessons. Cite evidence (episode or memory ids, or external refs like a PR URL) when you have it. If "
            "this replaces an older memory, pass its id in supersedes. An identical active memory is not duplicated. "
            "Never include secrets: describe where a secret lives, not its value."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "project_id": _PROJECT,
                "type": {"type": "string", "enum": list(MEMORY_TYPES)},
                "title": {"type": "string", "maxLength": 120, "description": "Short headline in plain words: what this is about and when it applies, as you would search for it. One line."},
                "statement": {"type": "string", "description": "One self-contained sentence (max 1000 chars)."},
                "why": {"type": "string", "description": "Reason or cause. Required for decision and lesson."},
                "how": {"type": "string", "description": "How to apply it, or how it was found."},
                "impact": {"type": "string", "enum": ["low", "medium", "high"]},
                "impact_note": {"type": "string"},
                "evidence": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"kind": {"type": "string", "enum": ["episode", "memory", "external"]},
                                       "ref": {"type": "string"}},
                        "required": ["kind", "ref"],
                    },
                },
                "tags": _TAGS,
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "paths": {"type": "array", "items": _PATHS, "maxItems": MAX_GLOBS,
                          "description": "Repo-relative globs, e.g. db/**/*.sql; ** matches zero or more levels."},
                "supersedes": {"type": "string", "description": "Id of the memory this one replaces."},
                "agent_id": _AGENT,
            },
            "required": ["project_id", "type", "statement"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.supersede",
        description=(
            "Close a memory that is no longer true, with a reason. It stays readable as history "
            "(memory.recall with include_closed) but no longer appears in normal recall. To replace it with a new "
            "version, prefer memory.save with supersedes."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {"type": "string"},
                "reason": {"type": "string"},
                "replacement_id": {"type": "string"},
                "agent_id": _AGENT,
            },
            "required": ["memory_id", "reason"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.recall",
        description=(
            "Search the project's memories and notes (and global rules) by meaning and by exact terms. Ask a "
            "question or name the identifier you need (ticket, config key, error). Results are cut to budget_chars, and an item longer than max_item_chars is clipped (clipped: true; memory.get returns it whole). "
            "Closed memories are hidden unless include_closed is true (useful for 'what did we use before?'). "
            "Each item reports its similarity to the query (0-1, null if unknown): items being returned does not mean they answer the "
            "question, so say you do not know when none of them does."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "project_id": _PROJECT,
                "query": {"type": "string"},
                "kinds": {"type": "array", "items": {"type": "string", "enum": ["memory", "episode"]}},
                "include_global": {"type": "boolean", "default": True},
                "include_closed": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                "budget_chars": {"type": "integer", "minimum": 200, "default": 12000},
                "max_item_chars": {"type": "integer", "minimum": 200, "maximum": 20000, "default": 4000},
                "agent_id": _AGENT,
            },
            "required": ["project_id", "query"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.get",
        description="Fetch one memory (with its sources and validity) or one episode by id.",
        inputSchema={
            "type": "object",
            "properties": {"id": {"type": "string"}, "agent_id": _AGENT},
            "required": ["id"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.list",
        description=(
            "List the latest notes of a project (kind=episode, optionally one event_type) or its memories "
            "(kind=memory, optionally one type), newest first, without a search query. Use memory.recall to search."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "project_id": _PROJECT,
                "kind": {"type": "string", "enum": ["episode", "memory"], "default": "episode"},
                "event_type": {"type": "string"},
                "type": {"type": "string", "enum": list(MEMORY_TYPES)},
                "since": {"type": "string", "description": "ISO 8601 timestamp, inclusive."},
                "include_closed": {"type": "boolean", "default": False},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 20},
                "agent_id": _AGENT,
            },
            "required": ["project_id"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.digest",
        description="At the start of work on a project, list its key memories (every active constraint and every "
                    "high-impact memory, project first, then global) one line each, with id, type, impact and "
                    "paths. It shows rules you would not think to search for. Read one in full with memory.get, "
                    "or search the rest with memory.recall. Local, no embedding request.",
        inputSchema={
            "type": "object",
            "properties": {"project_id": _PROJECT, "include_global": {"type": "boolean", "default": True},
                           "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 40},
                           "budget_chars": {"type": "integer", "minimum": 500, "maximum": 20000, "default": 4000},
                           "agent_id": _AGENT},
            "required": ["project_id"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.for_files",
        description="Before editing files, load active memories whose globs match those repo-relative paths. "
                    "Includes matching global rules by default. Local, deterministic and no embedding request.",
        inputSchema={
            "type": "object",
            "properties": {"project_id": _PROJECT,
                           "paths": {"type": "array", "items": _PATHS, "minItems": 1, "maxItems": MAX_FILES},
                           "include_global": {"type": "boolean", "default": True}, "limit": _LIMIT, "agent_id": _AGENT},
            "required": ["project_id", "paths"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.claim",
        description="When entering a worktree, record who is working in it. Use a unique agent_id per active session. "
                    "The same agent renews its claim; another agent gets acquired=false and the current claim. "
                    "Advisory only; this does not block editing or git.",
        inputSchema={
            "type": "object",
            "properties": {"project_id": _PROJECT, "worktree": _WORKTREE, "agent_id": _AGENT, "ttl_minutes": _TTL},
            "required": ["project_id", "worktree", "agent_id"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.claims",
        description="Inspect live worktree claims in a project before starting work. Expired claims are omitted.",
        inputSchema={
            "type": "object",
            "properties": {"project_id": _PROJECT, "worktree": _WORKTREE, "limit": _LIMIT, "agent_id": _AGENT},
            "required": ["project_id"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.release",
        description="Release your active worktree claim when done, with the same agent_id used to acquire it.",
        inputSchema={
            "type": "object",
            "properties": {"project_id": _PROJECT, "worktree": _WORKTREE, "agent_id": _AGENT},
            "required": ["project_id", "worktree", "agent_id"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="memory.projects",
        description="List projects, or create one (action=create). Writes to an unknown project are rejected.",
        inputSchema={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "create"], "default": "list"},
                "project_id": {"type": "string", "description": "Lowercase, 2-64 chars: letters, digits, . _ -"},
                "display_name": {"type": "string"},
                "description": {"type": "string"},
                "agent_id": _AGENT,
            },
            "additionalProperties": False,
        },
    ),
]

_TOOL_NAMES = {tool.name for tool in TOOLS}


def _dispatch(service: MemoryServiceV2) -> dict[str, Callable[..., dict]]:
    return {
        "memory.note": service.note,
        "memory.save": service.save,
        "memory.supersede": service.supersede,
        "memory.recall": service.recall,
        "memory.get": service.get,
        "memory.list": service.list,
        "memory.projects": service.projects,
        "memory.digest": service.digest,
        "memory.for_files": service.for_files,
        "memory.claim": service.claim,
        "memory.release": service.release,
        "memory.claims": service.claims,
    }


def _result(payload: dict, *, error: bool = False) -> CallToolResult:
    text = json.dumps(payload, ensure_ascii=False, default=str)
    return CallToolResult(content=[TextContent(type="text", text=text)], structuredContent=payload, isError=error)


# TypeErrors raised by Python when the arguments do not match the operation's signature
_SIGNATURE_ERROR = ("unexpected keyword argument", "required keyword-only argument", "required positional argument",
                    "got multiple values for")


def _log_call(name: str, agent: str, arguments: dict, payload: dict, started: float) -> None:
    """One event per call: what happened, never what was written or asked."""

    fields: dict[str, Any] = {
        "tool": name,
        "agent": agent,
        "ok": payload.get("ok", False),
        "project_id": payload.get("project_id") or arguments.get("project_id"),
        "duration_ms": round((time.monotonic() - started) * 1000, 1),
    }
    if not fields["ok"]:
        fields["error_code"] = payload.get("error", {}).get("code")
    elif name == "memory.recall":
        fields.update(items=len(payload.get("items", [])), mode=payload.get("mode"),
                      degraded=bool(payload.get("degraded")), best_similarity=payload.get("best_similarity"))
    elif name == "memory.save":
        fields.update(type=arguments.get("type"), created=payload.get("created"),
                      superseded=bool(payload.get("superseded")))
    elif name == "memory.note":
        fields.update(event_type=arguments.get("event_type") or "observation", seen_before=payload.get("seen_before"))
    elif name == "memory.list":
        fields.update(count=payload.get("count"))
    (log.info if fields["ok"] else log.warning)("memory.tool", **fields)


def call(service: MemoryServiceV2, name: str, arguments: dict[str, Any] | None) -> CallToolResult:
    """Run one tool call. Separate from the MCP server so it can be tested directly."""

    started = time.monotonic()
    arguments = dict(arguments or {})
    raw_agent = arguments.pop("agent_id", "")
    claim_write = name in {"memory.claim", "memory.release"}
    valid_agent = isinstance(raw_agent, str) and 1 <= len(raw_agent.strip()) <= 64
    agent = str(raw_agent or "agent").strip()[:64] or "agent"
    if name not in _TOOL_NAMES:
        payload = {"ok": False, "error": {"code": "unknown_tool", "message": f"unknown tool {name!r}",
                                          "details": {"tools": sorted(_TOOL_NAMES)}}}
    elif claim_write and not valid_agent:
        payload = {"ok": False, "error": {"code": "invalid_argument",
                                          "message": "use an explicit, unique agent_id (max 64 characters)"}}
    else:
        try:
            payload = {"ok": True, **_dispatch(service)[name](Caller(actor=agent), **arguments)}
        except ServiceError as exc:
            payload = {"ok": False, "error": exc.to_dict()}
        except TypeError as exc:
            if not any(marker in str(exc) for marker in _SIGNATURE_ERROR):
                raise  # a bug, not a bad argument: let the MCP layer report it as an internal error
            payload = {"ok": False, "error": {"code": "invalid_argument", "message": str(exc)}}
    _log_call(name, agent, arguments, payload, started)
    return _result(payload, error=not payload["ok"])


def register_tools_v2(server: Server, service: MemoryServiceV2) -> None:
    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return TOOLS

    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict) -> CallToolResult:
        # The service does blocking work (SQLite, the embedding provider for recall): keep it
        # off the event loop, so one slow call never stalls the other sessions or /health.
        return await asyncio.to_thread(call, service, name, arguments)
