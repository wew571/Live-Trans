"""Persistent user-confirmed names and dialogue terminology for each game."""

import hashlib
import json
import ntpath
import os
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Iterable
from unicodedata import normalize

from core.config import APP_NAME


_GAME_ID = re.compile(r"[a-zA-Z0-9_-]{1,100}")
_DOS_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|(?:COM|LPT)[0-9])", re.IGNORECASE)
_LATIN_WORD_CHARACTER = r"[a-z0-9_\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff]"
_SPEAKER_ROW = re.compile(r"((?:\\[\\=]|\\(?![\\=])|[^\\=])*)=(.*)")
_ESCAPED_NAME_CHAR = re.compile(r"\\([\\=])")


def normalize_name(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def _storage() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    return base / APP_NAME / "speaker-names"


def game_dictionary_path(game_id: str) -> Path:
    if not _GAME_ID.fullmatch(game_id) or _DOS_DEVICE.fullmatch(game_id):
        raise ValueError("Invalid game dictionary ID.")
    return _storage() / f"{game_id}.json"


def window_game_id(pid: int) -> str | None:
    from core.window_capture import window_executable

    path = window_executable(pid)
    if path is None:
        return None
    key = ntpath.normcase(ntpath.normpath(str(path)))
    return f"window-{hashlib.sha256(key.encode('utf-8')).hexdigest()}"


def desktop_game_id(label: str) -> str:
    key = normalize_name(label)
    if not key:
        raise ValueError("Enter a game dictionary name.")
    return f"desktop-{hashlib.sha256(key.encode('utf-8')).hexdigest()}"


def list_game_dictionaries() -> tuple[tuple[str, str], ...]:
    catalog = []
    for path in _storage().glob("*.json"):
        try:
            payload = _read_payload(path)
        except (OSError, ValueError):
            continue
        catalog.append((path.stem, payload.get("label") or path.stem))
    return tuple(sorted(catalog, key=lambda pair: (pair[1].casefold(), pair[0])))


@dataclass(frozen=True)
class GameTerm:
    source: str
    target: str
    scope: str = "speaker"
    variants: tuple[str, ...] = ()


class SpeakerListError(ValueError):
    def __init__(self, line: int, reason: str):
        super().__init__(f"Invalid speaker list line {line}: {reason}")
        self.line = line
        self.reason = reason


def _escape_speaker_source(source: str) -> str:
    return source.replace("\\", "\\\\").replace("=", "\\=")


def _parse_speaker_list(text: str) -> dict[str, tuple[int, GameTerm]]:
    parsed = {}
    for line, row in enumerate(text.splitlines(), start=1):
        if not row.strip():
            continue
        match = _SPEAKER_ROW.fullmatch(row)
        if match is None:
            raise SpeakerListError(line, "separator")
        source, target = match.groups()
        source = _ESCAPED_NAME_CHAR.sub(r"\1", source.strip())
        target = target.strip()
        key = normalize_name(source)
        if not key or not target:
            raise SpeakerListError(line, "empty")
        if key in parsed:
            raise SpeakerListError(line, "duplicate")
        parsed[key] = line, GameTerm(source, target)
    return parsed


@dataclass(frozen=True)
class _DictionaryState:
    entries: tuple[GameTerm, ...]
    revision: int
    speakers: dict[str, GameTerm]
    dialogue_forms: dict[str, tuple[str, GameTerm]]
    dialogue_pattern: re.Pattern[str] | None
    glossary_forms: dict[str, tuple[str, GameTerm]]
    glossary_pattern: re.Pattern[str] | None


class GameDictionary:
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
                entries = tuple(_read_term(row) for row in payload["entries"])
        self._state = _compile_terms(entries, revision=0)

    @property
    def entries(self) -> tuple[GameTerm, ...]:
        return self._state.entries

    @property
    def revision(self) -> int:
        return self._state.revision

    def replace(self, entries: Iterable[GameTerm]) -> None:
        with self._write_lock:
            state = _compile_terms(entries, revision=self.revision + 1)
            if self._path is not None:
                self._write(state.entries)
            self._state = state

    @property
    def is_saved(self) -> bool:
        return self._path is not None and self._path.is_file()

    def delete(self) -> None:
        with self._write_lock:
            state = _compile_terms((), revision=self.revision + 1)
            if self._path is not None:
                self._path.unlink(missing_ok=True)
            self._state = state

    def speaker(self, text: str) -> str | None:
        term = self._state.speakers.get(normalize_name(text))
        return term.target if term is not None else None

    def speaker_list_text(self) -> str:
        return "\n".join(
            f"{_escape_speaker_source(term.source)} = {term.target}"
            for term in self.entries if term.scope != "dialogue"
        )

    def replace_speaker_list(self, text: str) -> int:
        rows = _parse_speaker_list(text)
        with self._write_lock:
            entries = self.entries
            old_speakers = {normalize_name(term.source): term for term in entries if term.scope != "dialogue"}
            speakers = []
            shared = set()
            for key, (_, term) in rows.items():
                old = old_speakers.get(key)
                if old is not None:
                    for variant in old.variants:
                        other = rows.get(normalize_name(variant))
                        if other is not None:
                            raise SpeakerListError(other[0], "duplicate")
                    if old.scope == "both" and old.target == term.target:
                        shared.add(key)
                        term = replace(term, scope="both", variants=old.variants)
                    else:
                        term = replace(term, variants=old.variants)
                speakers.append(term)

            dialogue = [
                replace(term, scope="dialogue") for term in entries
                if term.scope == "dialogue" or (term.scope == "both" and normalize_name(term.source) not in shared)
            ]
            updated = (*speakers, *dialogue)
            if updated != entries or not self.is_saved:
                self.replace(updated)
        return len(rows)

    def dialogue(self, text: str, *, include_speaker_names: bool = False) -> tuple[tuple[str, str], ...]:
        state = self._state
        if include_speaker_names:
            forms, pattern = state.glossary_forms, state.glossary_pattern
        else:
            forms, pattern = state.dialogue_forms, state.dialogue_pattern
        if pattern is None:
            return ()
        found = {}
        for match in pattern.finditer(normalize_name(text)):
            source, term = forms[match.group()]
            found[(source, term.target)] = None
        return tuple(found)

    def confirm_speaker(self, source: str, target: str, include_dialogue: bool = False) -> None:
        key = normalize_name(source)
        target = target.strip()
        with self._write_lock:
            state = self._state
            speaker = state.speakers.get(key)
            dialogue_form = state.dialogue_forms.get(key)
            dialogue = dialogue_form[1] if dialogue_form else None
            entries = list(state.entries)

            if speaker is not None and speaker is dialogue:
                index = entries.index(speaker)
                if include_dialogue:
                    entries[index] = replace(speaker, target=target)
                elif target != speaker.target:
                    entries[index] = replace(speaker, target=target, scope="speaker")
                    entries.insert(index + 1, replace(speaker, scope="dialogue"))
            else:
                updated_speaker = replace(speaker, target=target) if speaker else GameTerm(source, target)
                if include_dialogue:
                    if dialogue is not None:
                        if dialogue == replace(updated_speaker, scope="dialogue", target=dialogue.target):
                            entries.remove(dialogue)
                            updated_speaker = replace(updated_speaker, scope="both")
                        else:
                            entries[entries.index(dialogue)] = replace(dialogue, target=target)
                    elif all(
                        normalize_name(form) not in state.dialogue_forms
                        for form in (updated_speaker.source, *updated_speaker.variants)
                    ):
                        updated_speaker = replace(updated_speaker, scope="both")
                    else:
                        entries.append(GameTerm(source, target, "dialogue"))
                if speaker is not None:
                    entries[entries.index(speaker)] = updated_speaker
                else:
                    entries.append(updated_speaker)

            if tuple(entries) != state.entries:
                self.replace(entries)

    def _write(self, entries: tuple[GameTerm, ...]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        pending = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._path.parent, delete=False) as stream:
                pending = Path(stream.name)
                json.dump({"label": self._label, "entries": [asdict(term) for term in entries]}, stream,
                          ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            pending.replace(self._path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)


def _compile_terms(entries: Iterable[GameTerm], revision: int) -> _DictionaryState:
    validated = []
    speakers = {}
    speaker_forms = {}
    dialogue_forms = {}
    for entry in entries:
        if not isinstance(entry, GameTerm) or entry.scope not in ("speaker", "dialogue", "both"):
            raise ValueError("Invalid game dictionary term or scope.")
        if not isinstance(entry.variants, (tuple, list)):
            raise ValueError("Game dictionary variants must be a sequence of names.")
        forms = {}
        for value in (entry.source, *entry.variants):
            key = normalize_name(value) if isinstance(value, str) else ""
            if not key:
                raise ValueError("Game dictionary source and variants must contain text.")
            forms.setdefault(key, value.strip())
        if not isinstance(entry.target, str) or not entry.target.strip():
            raise ValueError("Game dictionary target must contain text.")

        source, *variants = forms.values()
        term = GameTerm(source, entry.target.strip(), entry.scope, tuple(variants))
        validated.append(term)
        for key, form in forms.items():
            if term.scope in ("speaker", "both"):
                if key in speakers:
                    raise ValueError(f"Duplicate speaker name or variant: {form}")
                speakers[key] = term
                speaker_forms[key] = (form, term)
            if term.scope in ("dialogue", "both"):
                if key in dialogue_forms:
                    raise ValueError(f"Duplicate dialogue term or variant: {form}")
                dialogue_forms[key] = (form, term)

    glossary_forms = speaker_forms | dialogue_forms
    return _DictionaryState(
        tuple(validated), revision, speakers, dialogue_forms, _dialogue_pattern(dialogue_forms),
        glossary_forms, _dialogue_pattern(glossary_forms),
    )


def _dialogue_pattern(forms):
    alternatives = [_dialogue_alternative(key) for key in sorted(forms, key=len, reverse=True)]
    return re.compile("|".join(alternatives)) if alternatives else None


def _dialogue_alternative(key: str) -> str:
    # Latin names use word boundaries, while Japanese names can touch particles.
    left = f"(?<!{_LATIN_WORD_CHARACTER})" if re.fullmatch(_LATIN_WORD_CHARACTER, key[0]) else ""
    right = f"(?!{_LATIN_WORD_CHARACTER})" if re.fullmatch(_LATIN_WORD_CHARACTER, key[-1]) else ""
    return left + re.escape(key) + right


def _read_payload(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise ValueError("Invalid game dictionary file.")
    if payload.get("label") is not None and not isinstance(payload["label"], str):
        raise ValueError("Invalid game dictionary label.")
    return payload


def _read_term(row) -> GameTerm:
    if not isinstance(row, dict) or "source" not in row or "target" not in row:
        raise ValueError("Invalid saved game dictionary term.")
    variants = row.get("variants", [])
    if not isinstance(variants, list):
        raise ValueError("Invalid saved game dictionary variants.")
    return GameTerm(row["source"], row["target"], row.get("scope", "speaker"), tuple(variants))
