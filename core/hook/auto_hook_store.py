"""Backward-compatible per-game persistence for text hook streams, speaker pairing, and auto-hooks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import struct
from tempfile import NamedTemporaryFile

from core.config import config_dir

MAX_AUTO_HOOKS = 16

_HEX_RVA_RE = re.compile(r"[0-9a-fA-F]{1,16}\Z")
_ARG_SLOT_RE = re.compile(
    r"(?:arg[0-7]|rcx|rdx|r8|r9|eax|ecx|edx|stack[0-7])"
    r"(?:\+(?:deref|0x[0-9a-fA-F]{1,4}|off0x[0-9a-fA-F]{1,4}|sso8|sso16))?\Z"
)
_PE_FINGERPRINT_RE = re.compile(r"[0-9a-fA-F]{8}:[0-9a-fA-F]{8}\Z")
_VALID_AUTO_HOOK_ENCODINGS = frozenset({"utf-16-le", "utf-8", "utf-32-le", "cp932"})

__all__ = [
    "MAX_AUTO_HOOKS",
    "SavedHookConfig",
    "compute_pe_fingerprint",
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
    pe_fingerprint: str | None = None


def compute_pe_fingerprint(pe_path: Path) -> str | None:
    """Return ``"<timestamp_hex>:<size_of_image_hex>"`` for a valid PE32/PE32+ image, else None."""
    if not isinstance(pe_path, (str, os.PathLike)):
        return None
    try:
        path = Path(pe_path)
        if not path.is_file():
            return None
        with path.open("rb") as fh:
            dos = fh.read(0x40)
            if len(dos) < 0x40 or dos[:2] != b"MZ":
                return None
            (pe_off,) = struct.unpack_from("<I", dos, 0x3C)
            fh.seek(pe_off)
            nt_head = fh.read(24)
            if len(nt_head) < 24 or nt_head[:4] != b"PE\x00\x00":
                return None
            (timestamp,) = struct.unpack_from("<I", nt_head, 8)
            (opt_size,) = struct.unpack_from("<H", nt_head, 20)
            if opt_size < 60:
                return None
            opt_head = fh.read(60)
            if len(opt_head) < 60:
                return None
            (magic,) = struct.unpack_from("<H", opt_head, 0)
            if magic not in (0x010B, 0x020B):
                return None
            (size_of_image,) = struct.unpack_from("<I", opt_head, 56)
            if size_of_image <= 0:
                return None
            return f"{timestamp:08x}:{size_of_image:08x}"
    except (OSError, struct.error, TypeError, ValueError):
        return None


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


def _normalize_pe_fingerprint(raw_fp: object) -> str | None:
    if not isinstance(raw_fp, str) or _PE_FINGERPRINT_RE.fullmatch(raw_fp) is None:
        return None
    return raw_fp.lower()


def _strip_auto_stream(stream: str | None) -> str | None:
    if isinstance(stream, str) and stream.startswith("auto:"):
        return None
    return stream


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
        pe_fingerprint = _normalize_pe_fingerprint(raw.get("pe_fingerprint"))
        return SavedHookConfig(
            dialogue_stream=dialogue,
            speaker_stream=speaker,
            auto_hooks=auto_hooks,
            secondary_dialogue_stream=secondary,
            pe_fingerprint=pe_fingerprint,
        )

    return None


def load_game_hook_config(root: Path, game_exe: Path) -> SavedHookConfig:
    primary = stream_config_path(root, game_exe)
    loaded = load_hook_config(primary)
    if loaded is None and not primary.is_file():
        loaded = load_hook_config(legacy_stream_config_path(root, game_exe))
    if loaded is None:
        return SavedHookConfig()
    if loaded.pe_fingerprint is not None:
        current_fp = compute_pe_fingerprint(game_exe)
        if current_fp is not None and current_fp != loaded.pe_fingerprint:
            return SavedHookConfig(
                dialogue_stream=_strip_auto_stream(loaded.dialogue_stream),
                speaker_stream=_strip_auto_stream(loaded.speaker_stream),
                auto_hooks=(),
                secondary_dialogue_stream=_strip_auto_stream(loaded.secondary_dialogue_stream),
                pe_fingerprint=current_fp,
            )
    return loaded


def save_hook_config(path: Path, config: SavedHookConfig) -> None:
    dialogue, secondary, speaker = _sanitize_streams(
        config.dialogue_stream,
        config.secondary_dialogue_stream,
        config.speaker_stream,
    )
    deduped_valid_auto_hooks = _normalize_auto_hooks(config.auto_hooks)
    pe_fingerprint = _normalize_pe_fingerprint(config.pe_fingerprint)

    payload: dict[str, object] = {
        "dialogue": dialogue,
        "speaker": speaker,
        "auto_hooks": list(deduped_valid_auto_hooks),
    }
    if secondary is not None:
        payload["secondary_dialogue"] = secondary
    if pe_fingerprint is not None:
        payload["pe_fingerprint"] = pe_fingerprint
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
