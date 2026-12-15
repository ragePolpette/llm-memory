"""Platform-independent, repo-relative path globbing without touching the filesystem."""

from collections.abc import Sequence
from fnmatch import fnmatchcase
from functools import lru_cache

MAX_GLOBS = 20
MAX_FILES = 50
MAX_PATH_LENGTH = 240


def normalize_path(value: object, *, pattern: bool = False) -> str:
    if not isinstance(value, str) or not value or len(value) > MAX_PATH_LENGTH:
        raise ValueError(f"each path must be a non-empty string of at most {MAX_PATH_LENGTH} characters")
    if any(ord(c) < 32 or ord(c) == 127 for c in value) or ":" in value:
        raise ValueError("use repo-relative paths without drive letters or control characters")
    value = value.replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("use repo-relative paths without empty segments or dot traversal")
    if pattern and any("**" in part and part != "**" for part in parts):
        raise ValueError("** must be a complete path segment")
    return value


def paths_arg(values: object, *, pattern: bool) -> list[str]:
    limit = MAX_GLOBS if pattern else MAX_FILES
    minimum = 0 if pattern else 1
    if not isinstance(values, list) or not minimum <= len(values) <= limit:
        raise ValueError(f"paths must be an array of {minimum} to {limit} strings")
    return list(dict.fromkeys(normalize_path(value, pattern=pattern) for value in values))


def _literal_brackets(segment: str) -> str:
    """fnmatch reads [..] as a character class; here only * and ? are wildcards, so [id].tsx means [id].tsx."""
    return segment.replace("[", "[[]")


def matches(path: Sequence[str], pattern: Sequence[str]) -> bool:
    """* and ? stay within one segment; ** consumes zero or more segments; [ and ] are literal."""
    pattern = [segment if segment == "**" else _literal_brackets(segment) for segment in pattern]

    @lru_cache(maxsize=None)
    def visit(i: int, j: int) -> bool:
        if j == len(pattern):
            return i == len(path)
        if pattern[j] == "**":
            return visit(i, j + 1) or (i < len(path) and visit(i + 1, j))
        return i < len(path) and fnmatchcase(path[i], pattern[j]) and visit(i + 1, j + 1)

    return visit(0, 0)
