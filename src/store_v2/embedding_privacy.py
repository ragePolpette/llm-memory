"""Local redaction at the only v2 embedding HTTP boundary."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import ClassVar

from .secrets import scan_text

POLICY_VERSION = "anon-core-verified-v1"
WITHHELD = "[SENSITIVE_TEXT_WITHHELD]"


class EmbeddingPrivacyError(RuntimeError):
    """The request cannot safely be sent to a provider."""


def engine_version() -> str:
    try:
        return version("persona-anon-core")
    except PackageNotFoundError:
        return "not-installed"


@dataclass(frozen=True)
class _Value:
    kind: str
    value: str = field(repr=False)
    placeholder: str
    case_sensitive: bool


@dataclass
class _EphemeralMapping:
    """One map per text; never persisted, returned or shared between requests."""

    glossary: ClassVar[tuple] = ()
    allowlist: ClassVar[tuple] = ()
    _values: dict[tuple[str, str, bool], _Value] = field(default_factory=dict, repr=False)
    _numbers: dict[str, int] = field(default_factory=dict)

    @property
    def entries(self) -> tuple[_Value, ...]:
        return tuple(self._values.values())

    def is_allowed(self, text: str) -> bool:
        return False

    def placeholder_for(self, kind: str, value: str, *, case_sensitive: bool = False) -> str:
        key = (kind, value if case_sensitive else value.casefold(), case_sensitive)
        if key not in self._values:
            number = self._numbers.get(kind, 0) + 1
            self._numbers[kind] = number
            self._values[key] = _Value(kind, value, f"[[{kind}_{number}]]", case_sensitive)
        return self._values[key].placeholder

    def lookup(self, kind: str, number: int) -> _Value | None:
        placeholder = f"[[{kind}_{number}]]"
        return next((entry for entry in self.entries if entry.placeholder == placeholder), None)


def _unavailable(_: str) -> str:
    raise EmbeddingPrivacyError("installed local embedding redactor unavailable; nothing sent")


def load_redactor() -> Callable[[str], str] | None:
    """Return no redactor only when Anon Core is genuinely absent."""
    try:
        from anon_core.engine import anonymize_text, verify
    except ModuleNotFoundError as exc:
        if exc.name == "anon_core" and engine_version() == "not-installed":
            return None
        return _unavailable
    except Exception:
        return _unavailable

    def redact(text: str) -> str:
        """Redact deterministically without any network calls, vault, or raw fallback."""
        try:
            if not text.strip():
                return " "
            # Legacy imports and recall queries bypass the normal v2 write-time secret veto.
            # Withhold the entire input if it contains a credential: masking only a match
            # (e.g. the header of a PEM block) could leave part of the credential visible.
            if scan_text(text):
                return WITHHELD
            mapping = _EphemeralMapping()
            masked, _ = anonymize_text(text, mapping)
            if not isinstance(masked, str) or not masked.strip():
                return WITHHELD
            if verify({"text": masked}, mapping) or scan_text(masked):
                return WITHHELD
            return masked
        except Exception:
            # Third-party errors may include source text. Don't propagate their detail.
            raise EmbeddingPrivacyError("local embedding redaction failed; nothing sent") from None

    return redact
