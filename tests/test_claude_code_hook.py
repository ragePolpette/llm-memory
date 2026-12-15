"""The Claude Code hook script: project resolution, what it injects, and that it never gets in the way."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "llm_memory_hook", Path(__file__).parents[1] / "integrations" / "claude_code" / "llm_memory_hook.py")
hook = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hook)

PROJECTS = [
    {"root": "C:/Users/me", "project_id": "home"},
    {"root": "C:/Users/me/Tools", "project_id": "tools"},
    {"root": "C:/web/App", "project_id": "app"},
    {"root": "C:/web/App-*", "project_id": "app"},
    {"root": "C:/web/app-md", "project_id": "app-md"},
    {"root": "C:/web/app-*", "project_id": "wildcard-only"},
]


@pytest.mark.parametrize("path, expected", [
    ("C:\\Users\\me\\Tools\\x\\a.py", ("tools", 4)),
    ("c:/users/ME/notes.md", ("home", 3)),
    ("C:/web/App/db/x.sql", ("app", 3)),
    ("C:\\web\\App-feature-1\\src\\a.cs", ("app", 3)),
    ("C:/web/app-md/files/a.md", ("app-md", 3)),     # exact root beats a wildcard of the same depth
    ("C:/web/Other/a.md", None),
    ("D:/Users/me/a.md", None),
    ("C:/web", None),
])
def test_resolve_project(path, expected):
    assert hook.resolve_project(path, PROJECTS) == expected


def test_relative_path_uses_forward_slashes():
    assert hook.relative_path("C:\\web\\App-x\\db\\2027\\a.sql", 3) == "db/2027/a.sql"


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(hook.tempfile, "gettempdir", lambda: str(tmp_path))
    return {**hook.DEFAULTS, "projects": PROJECTS}


@pytest.fixture
def server(monkeypatch):
    """Records the calls and answers from a script."""

    calls, answers = [], {}

    def fake(config, name, arguments):
        calls.append((name, arguments))
        return answers.get(name)

    monkeypatch.setattr(hook, "call_tool", fake)
    return calls, answers


def test_session_start_injects_the_digest_for_the_project_of_the_cwd(config, server):
    calls, answers = server
    answers["memory.digest"] = {"ok": True, "items": [{"id": "x"}], "text": "llm-memory, project app: 1 of 1\n- a1b2c3d4 constraint: Rule"}
    out = hook.session_start({"cwd": "C:\\web\\App-feature"}, config)
    context = out["hookSpecificOutput"]
    assert context["hookEventName"] == "SessionStart" and "- a1b2c3d4 constraint: Rule" in context["additionalContext"]
    assert calls[0][1]["project_id"] == "app"
    assert hook.session_start({"cwd": "C:/elsewhere"}, config) is None
    answers["memory.digest"] = {"ok": True, "items": [], "text": "empty"}
    assert hook.session_start({"cwd": "C:/web/App"}, config) is None


def item(id_, similarity, text="Use X.", type_="constraint", impact="high"):
    return {"id": id_, "kind": "memory", "type": type_, "impact": impact, "similarity": similarity, "text": text}


def test_user_prompt_keeps_matching_items_once_per_session(config, server):
    calls, answers = server
    answers["memory.recall"] = {"ok": True, "items": [item("aaaaaaaa-1", 0.71), item("bbbbbbbb-2", 0.42),
                                                      item("cccccccc-3", None)]}
    data = {"cwd": "C:/web/App", "session_id": "s1", "prompt": "how do I write the production migration script?"}
    first = hook.user_prompt(data, config)["hookSpecificOutput"]["additionalContext"]
    assert "aaaaaaaa constraint/high (0.71): Use X." in first and "bbbbbbbb" not in first and "cccccccc" not in first
    assert calls[0][1]["max_item_chars"] == hook.DEFAULTS["item_chars"] and calls[0][1]["limit"] == hook.DEFAULTS["recall_limit"]
    assert hook.user_prompt(data, config) is None                      # same memory, same session: silent
    assert hook.user_prompt({**data, "session_id": "s2"}, config) is not None


@pytest.mark.parametrize("prompt", ["ok", "/clear", "   ", "short question?"])
def test_user_prompt_ignores_short_prompts_and_slash_commands(config, server, prompt):
    calls, answers = server
    answers["memory.recall"] = {"ok": True, "items": [item("aaaaaaaa-1", 0.9)]}
    assert hook.user_prompt({"cwd": "C:/web/App", "session_id": "s", "prompt": prompt}, config) is None
    assert calls == []


def test_pre_edit_sends_the_repo_relative_path_and_gives_no_permission_decision(config, server):
    calls, answers = server
    answers["memory.for_files"] = {"ok": True, "items": [
        {"id": "dddddddd-4", "type": "constraint", "statement": "Never use DATEFROMPARTS.", "title": "", "paths": ["db/**"]}]}
    data = {"tool_name": "Write", "session_id": "s1", "cwd": "C:/web/App-x",
            "tool_input": {"file_path": "C:\\web\\App-x\\db\\2027\\a.sql", "content": "..."}}
    out = hook.pre_edit(data, config)["hookSpecificOutput"]
    assert calls[0] == ("memory.for_files", {"project_id": "app", "paths": ["db/2027/a.sql"], "limit": 10})
    assert out["hookEventName"] == "PreToolUse" and "dddddddd constraint: Never use DATEFROMPARTS." in out["additionalContext"]
    assert "permissionDecision" not in out
    assert hook.pre_edit(data, config) is None                          # once per session
    assert hook.pre_edit({**data, "tool_name": "Bash"}, config) is None
    assert hook.pre_edit({**data, "tool_input": {"file_path": "D:/x/a.sql"}, "session_id": "s9"}, config) is None


def run_main(monkeypatch, capsys, argv, stdin, config_path):
    monkeypatch.setenv("LLM_MEMORY_HOOKS_CONFIG", str(config_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(stdin))
    code = hook.main(argv)
    return code, capsys.readouterr().out


def test_main_never_blocks_and_prints_json_only_when_there_is_something(monkeypatch, capsys, tmp_path, server):
    calls, answers = server
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"projects": PROJECTS}), encoding="utf-8")
    answers["memory.digest"] = {"ok": True, "items": [{"id": "x"}], "text": "digest text"}
    code, out = run_main(monkeypatch, capsys, ["session-start"], json.dumps({"cwd": "C:/web/App"}), path)
    assert code == 0 and json.loads(out)["hookSpecificOutput"]["additionalContext"].startswith("digest text")
    for argv, stdin in ((["nope"], "{}"), ([], "{}"), (["session-start"], "not json"), (["session-start"], "")):
        assert run_main(monkeypatch, capsys, argv, stdin, path) == (0, "")
    answers.clear()
    assert run_main(monkeypatch, capsys, ["session-start"], json.dumps({"cwd": "C:/web/App"}), path) == (0, "")


def test_main_survives_a_missing_config_and_a_dead_server(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("LLM_MEMORY_HOOK_DEBUG", "1")
    monkeypatch.setattr(hook.tempfile, "gettempdir", lambda: str(tmp_path))
    config = tmp_path / "c.json"
    config.write_text(json.dumps({"url": "http://127.0.0.1:9", "timeout_s": 0.5, "projects": PROJECTS}), encoding="utf-8")
    assert run_main(monkeypatch, capsys, ["session-start"], json.dumps({"cwd": "C:/web/App"}), config) == (0, "")
    assert "session-start" in (tmp_path / "llm-memory-hook.log").read_text(encoding="utf-8")
    assert run_main(monkeypatch, capsys, ["session-start"], "{}", tmp_path / "missing.json") == (0, "")
