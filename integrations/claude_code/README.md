# Claude Code hooks for llm-memory

`memory.recall` only answers when the agent thinks to ask. These hooks bring the memories to the
model at three moments:

| Hook | When | What the model gets |
|---|---|---|
| `session-start` | `SessionStart` (startup, resume, clear, compact) | `memory.digest`: one line per active constraint and high-impact memory of the project |
| `user-prompt` | `UserPromptSubmit` | up to 4 memories that match the prompt (similarity of at least 0.5, never the same one twice in a session) |
| `pre-edit` | `PreToolUse` on `Edit` and `Write` | the memories whose `paths` globs match the file about to change (once per session each) |

## Setup

1. Copy `llm_memory_hook.py` somewhere stable. Python 3.9 or newer, no packages.
2. Copy `hooks.example.json` to `~/.claude/llm-memory-hooks.json` and list your projects: `root` is a
   directory (`*` allowed inside a segment, so `C:/work/app-*` covers every worktree), `project_id` is the
   llm-memory project. The deepest root wins; at equal depth a root without wildcards wins.
3. Merge `settings.example.json` into `~/.claude/settings.json` (or a project's `.claude/settings.json`),
   with the real path to the script. If the server needs a token, set `LLM_MEMORY_API_TOKEN` where Claude Code runs.
4. For `pre-edit` to find anything, save memories with `paths`: `memory.save` with
   `paths: ["db/**/*.sql"]` (repo-relative globs, case-sensitive).

## What it does not do

- It never blocks: any error, a server that is down or a slow answer ends silently with exit 0
  (`LLM_MEMORY_HOOK_DEBUG=1` logs the cause in the temp directory).
- `pre-edit` returns `additionalContext` only, with no `permissionDecision`: it does not approve or deny the edit.
  Claude Code's documentation does not say whether `additionalContext` alone is honoured for `PreToolUse`;
  check once that the model sees it (ask it what rules it was given for the file) before relying on it.
- `MultiEdit` and `NotebookEdit` are not covered: their input fields are not documented.
- Codex and other agents have no hooks: use `memory.digest` and `memory.for_files` from their instructions file.
