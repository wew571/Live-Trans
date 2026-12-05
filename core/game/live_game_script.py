"""Persistent O(1) pre-translated dialogue script store for each game."""

import hashlib
import json
import ntpath
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Iterable
from unicodedata import normalize

from core.config import APP_NAME
from core.game.live_game_dictionary import (
    _DOS_DEVICE,
    _GAME_ID,
    _LATIN_WORD_CHARACTER,
    desktop_game_id,
    window_game_id,
)

__all__ = [
    "GameScript",
    "ScriptEntry",
    "ScriptListError",
    "desktop_game_id",
    "list_game_scripts",
    "normalize_script_text",
    "path_game_id",
    "script_path",
    "window_game_id",
]

_SCRIPT_WHITESPACE = re.compile(
    rf"((?<={_LATIN_WORD_CHARACTER})\s+(?={_LATIN_WORD_CHARACTER}))|\s+"
)
_SCRIPT_ROW = re.compile(r"((?:\\[\\=]|\\(?![\\=])|[^\\=])*)=(.*)")
_ESCAPED_SOURCE_CHAR = re.compile(r"\\([\\=])")
_ESCAPED_TARGET_CHAR = re.compile(r"\\([\\n])")


def normalize_script_text(text: str) -> str:
    """Normalize text for deterministic O(1) script matching across OCR, Vision, and Text Hook."""
    normalized = normalize("NFKC", text).casefold().strip()
    return _SCRIPT_WHITESPACE.sub(lambda match: " " if match.group(1) is not None else "", normalized)


def _storage() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    return base / APP_NAME / "scripts"


def path_game_id(path: Path | str) -> str:
    """Return the canonical window-profile ID for a game executable path."""
    key = ntpath.normcase(ntpath.normpath(str(path)))
    return f"window-{hashlib.sha256(key.encode('utf-8')).hexdigest()}"


def script_path(game_id: str) -> Path:
    """Validate a game script ID and return its JSON file path under scripts/."""
    if not _GAME_ID.fullmatch(game_id) or _DOS_DEVICE.fullmatch(game_id):
        raise ValueError("Invalid game script ID.")
    return _storage() / f"{game_id}.json"


def list_game_scripts() -> tuple[tuple[str, str], ...]:
    """Return sorted (game_id, label) pairs for all saved game scripts."""
    catalog = []
    for path in _storage().glob("*.json"):
        try:
            payload = _read_payload(path)
        except (OSError, ValueError):
            continue
        catalog.append((path.stem, payload.get("label") or path.stem))
    return tuple(sorted(catalog, key=lambda pair: (pair[1].casefold(), pair[0])))


@dataclass(frozen=True)
class ScriptEntry:
    source: str
    target: str


class ScriptListError(ValueError):
    """Validation error reporting the 1-based line number and failure reason."""

    def __init__(self, line: int, reason: str):
        super().__init__(f"Invalid script list line {line}: {reason}")
        self.line = line
        self.reason = reason


def _escape_source(source: str) -> str:
    return source.replace("\\", "\\\\").replace("=", "\\=")


def _escape_target(target: str) -> str:
    return target.replace("\\", "\\\\").replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n")


def _unescape_target(target: str) -> str:
    return _ESCAPED_TARGET_CHAR.sub(lambda match: "\n" if match.group(1) == "n" else "\\", target)


def _parse_script_list(text: str) -> dict[str, tuple[int, ScriptEntry]]:
    parsed = {}
    for line, row in enumerate(text.splitlines(), start=1):
        if not row.strip():
            continue
        match = _SCRIPT_ROW.fullmatch(row)
        if match is None:
            raise ScriptListError(line, "separator")
        raw_source, raw_target = match.groups()
        source = _ESCAPED_SOURCE_CHAR.sub(r"\1", raw_source.strip())
        target = _unescape_target(raw_target.strip()).strip()
        key = normalize_script_text(source)
        if not key or not target.strip():
            raise ScriptListError(line, "empty")
        if key in parsed:
            raise ScriptListError(line, "duplicate")
        parsed[key] = line, ScriptEntry(source, target)
    return parsed


@dataclass(frozen=True)
class _ScriptState:
    entries: tuple[ScriptEntry, ...]
    revision: int
    lookup: dict[str, str]


class GameScript:
    """Thread-safe O(1) lookup store for pre-translated game script lines."""

    def __init__(self, path: Path | None = None, *, label: str | None = None):
        self._path = path
        self._label = label
        self._write_lock = RLock()
        entries = ()
        if path is not None:
            try:
                payload = _read_payload(path)
            except FileNotFoundError:
                pass
            else:
                self._label = payload.get("label") or self._label
                entries = tuple(_read_entry(row) for row in payload["entries"])
        self._state = _compile_entries(entries, revision=0)

    @property
    def entries(self) -> tuple[ScriptEntry, ...]:
        return self._state.entries

    @property
    def revision(self) -> int:
        return self._state.revision

    @property
    def is_saved(self) -> bool:
        return self._path is not None and self._path.is_file()

    def lookup(self, text: str) -> str | None:
        return self._state.lookup.get(normalize_script_text(text))

    def entries_text(self) -> str:
        return "\n".join(
            f"{_escape_source(entry.source)} = {_escape_target(entry.target)}"
            for entry in self.entries
        )

    def replace_entries_text(self, text: str) -> int:
        rows = _parse_script_list(text)
        updated = tuple(entry for _, entry in rows.values())
        with self._write_lock:
            if updated != self.entries or not self.is_saved:
                self.replace(updated)
        return len(updated)

    def replace(self, entries: Iterable[ScriptEntry]) -> None:
        with self._write_lock:
            state = _compile_entries(entries, revision=self.revision + 1)
            if self._path is not None:
                self._write(state.entries)
            self._state = state

    def delete(self) -> None:
        with self._write_lock:
            state = _compile_entries((), revision=self.revision + 1)
            if self._path is not None:
                self._path.unlink(missing_ok=True)
            self._state = state

    def _write(self, entries: tuple[ScriptEntry, ...]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        pending = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._path.parent, delete=False) as stream:
                pending = Path(stream.name)
                json.dump(
                    {"label": self._label, "entries": [asdict(entry) for entry in entries]},
                    stream,
                    ensure_ascii=False,
                    indent=2,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            pending.replace(self._path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)


def _compile_entries(entries: Iterable[ScriptEntry], revision: int) -> _ScriptState:
    validated = []
    lookup: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, ScriptEntry):
            raise ValueError("Invalid game script entry.")
        if not isinstance(entry.source, str) or not isinstance(entry.target, str):
            raise ValueError("Game script entry source and target must be strings.")
        source = entry.source.strip()
        target = entry.target.strip()
        key = normalize_script_text(source)
        if not key or not target:
            raise ValueError("Game script source and target must contain text.")
        if key in lookup:
            raise ValueError(f"Duplicate game script source: {source}")
        normalized_entry = ScriptEntry(source, target)
        validated.append(normalized_entry)
        lookup[key] = target
    return _ScriptState(tuple(validated), revision, lookup)


def _read_payload(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise ValueError("Invalid game script file.")
    if payload.get("label") is not None and not isinstance(payload["label"], str):
        raise ValueError("Invalid game script label.")
    return payload


def _read_entry(row) -> ScriptEntry:
    if not isinstance(row, dict) or "source" not in row or "target" not in row:
        raise ValueError("Invalid saved game script entry.")
    return ScriptEntry(row["source"], row["target"])
