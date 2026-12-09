"""Backward-compatible per-game persistence for text hook streams, speaker pairing, and auto-hooks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from core.config import config_dir

MAX_AUTO_HOOKS = 16

_HEX_RVA_RE = re.compile(r"[0-9a-fA-F]{1,16}\Z")
_ARG_SLOT_RE = re.compile(
    r"(?:arg[0-7]|rcx|rdx|r8|r9|ecx|edx|stack[0-7])(?:\+(?:deref|0x[0-9a-fA-F]{1,4}))?\Z"
)
_VALID_AUTO_HOOK_ENCODINGS = frozenset({"utf-16-le", "utf-8", "utf-32-le", "cp932"})

__all__ = [
    "MAX_AUTO_HOOKS",
    "SavedHookConfig",
    "is_valid_auto_hook_spec",
    "legacy_stream_config_path",
    "load_game_hook_config",
    "load_hook_config",
    "save_hook_config",
    "stream_config_path",
]


@dataclass(frozen=True)
class SavedHookConfig:
    dialogue_stream: str | None = None
    speaker_stream: str | None = None
    auto_hooks: tuple[str, ...] = ()
    secondary_dialogue_stream: str | None = None


def is_valid_auto_hook_spec(spec: str) -> bool:
    """Validate an auto-discovered hook specification string.

    Expected format: ``"auto:<ModuleName>+0x<hexRva>|<argSlot>|<encoding>"``.
    """
    if not isinstance(spec, str) or "\r" in spec or "\n" in spec:
        return False
    parts = spec.split("|")
    if len(parts) != 3:
        return False
    target, arg_slot, encoding = parts
    if not target.startswith("auto:"):
        return False
    module_name, sep, hex_rva = target[5:].rpartition("+0x")
    if sep != "+0x":
        return False
    if not module_name.strip() or any(ord(ch) < 0x20 for ch in module_name):
        return False
    if _HEX_RVA_RE.fullmatch(hex_rva) is None:
        return False
    if _ARG_SLOT_RE.fullmatch(arg_slot) is None:
        return False
    return encoding.isascii() and encoding.lower() in _VALID_AUTO_HOOK_ENCODINGS


def _stream_key(game_exe: Path) -> str:
    canonical_path = os.path.normcase(str(game_exe))
    return hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()


def stream_config_path(root: Path, game_exe: Path) -> Path:
    return config_dir(root) / "text-hook" / "streams" / f"{_stream_key(game_exe)}.json"


def legacy_stream_config_path(root: Path, game_exe: Path) -> Path:
    return root / "models/text-hook/streams" / f"{_stream_key(game_exe)}.json"


def _normalize_auto_hooks(raw_hooks: object) -> tuple[str, ...]:
    if not isinstance(raw_hooks, (list, tuple)):
        return ()
    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_hooks:
        if not isinstance(item, str) or item in seen:
            continue
        if not is_valid_auto_hook_spec(item):
            continue
        seen.add(item)
        deduped.append(item)
        if len(deduped) >= MAX_AUTO_HOOKS:
            break
    return tuple(deduped)


def _sanitize_streams(
    raw_dialogue: object,
    raw_secondary: object,
    raw_speaker: object,
) -> tuple[str | None, str | None, str | None]:
    dialogue = raw_dialogue if isinstance(raw_dialogue, str) and raw_dialogue else None
    secondary = raw_secondary if isinstance(raw_secondary, str) and raw_secondary else None
    if dialogue is not None and secondary == dialogue:
        secondary = None

    speaker = raw_speaker if isinstance(raw_speaker, str) else None
    if speaker and (speaker == dialogue or speaker == secondary):
        speaker = None

    return dialogue, secondary, speaker


def load_hook_config(path: Path) -> SavedHookConfig | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None

    if isinstance(raw, str):
        return SavedHookConfig(dialogue_stream=raw, speaker_stream=None, auto_hooks=()) if raw else None

    if isinstance(raw, dict):
        dialogue, secondary, speaker = _sanitize_streams(
            raw.get("dialogue"),
            raw.get("secondary_dialogue"),
            raw.get("speaker"),
        )
        auto_hooks = _normalize_auto_hooks(raw.get("auto_hooks", ()))
        return SavedHookConfig(
            dialogue_stream=dialogue,
            speaker_stream=speaker,
            auto_hooks=auto_hooks,
            secondary_dialogue_stream=secondary,
        )

    return None


def load_game_hook_config(root: Path, game_exe: Path) -> SavedHookConfig:
    primary = stream_config_path(root, game_exe)
    loaded = load_hook_config(primary)
    if loaded is None and not primary.is_file():
        loaded = load_hook_config(legacy_stream_config_path(root, game_exe))
    return loaded if loaded is not None else SavedHookConfig()


def save_hook_config(path: Path, config: SavedHookConfig) -> None:
    dialogue, secondary, speaker = _sanitize_streams(
        config.dialogue_stream,
        config.secondary_dialogue_stream,
        config.speaker_stream,
    )
    deduped_valid_auto_hooks = _normalize_auto_hooks(config.auto_hooks)

    payload: dict[str, object] = {
        "dialogue": dialogue,
        "speaker": speaker,
        "auto_hooks": list(deduped_valid_auto_hooks),
    }
    if secondary is not None:
        payload["secondary_dialogue"] = secondary
    serialized = json.dumps(payload, ensure_ascii=False)

    path.parent.mkdir(parents=True, exist_ok=True)
    pending: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as temporary:
            pending = Path(temporary.name)
            temporary.write(serialized)
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
