"""Clean-room Frida text hooking package for classic and modern Windows games."""

from __future__ import annotations

from core.hook.auto_hook_store import (
    MAX_AUTO_HOOKS,
    SavedHookConfig,
    compute_pe_fingerprint,
    is_valid_auto_hook_spec,
    legacy_stream_config_path,
    load_game_hook_config,
    load_hook_config,
    save_hook_config,
    stream_config_path,
)
from core.hook.detector import (
    EngineId,
    EngineProfile,
    detect_engine,
    find_chromium_renderer_pids,
    has_pe_cli_header,
    has_win32_text_or_dynamic_imports,
)
from core.hook.safety import (
    SafetyBlockError,
    SafetyReason,
    preflight_check,
    scan_anti_cheat_files,
    scan_anti_cheat_processes,
    verify_child_process,
    verify_target_process,
)
from core.hook.text_cleaner import (
    CleanedHookEvent,
    clean_hook_event,
    decode_payload,
    deduplicate_repeated_text,
    is_technical_noise,
    score_dialogue_priority,
    split_speaker_and_dialogue,
    strip_engine_tags,
)

__all__ = [
    "CleanedHookEvent",
    "EngineId",
    "EngineProfile",
    "MAX_AUTO_HOOKS",
    "SafetyBlockError",
    "SafetyReason",
    "SavedHookConfig",
    "clean_hook_event",
    "compute_pe_fingerprint",
    "decode_payload",
    "deduplicate_repeated_text",
    "detect_engine",
    "find_chromium_renderer_pids",
    "has_pe_cli_header",
    "has_win32_text_or_dynamic_imports",
    "is_technical_noise",
    "is_valid_auto_hook_spec",
    "legacy_stream_config_path",
    "load_game_hook_config",
    "load_hook_config",
    "preflight_check",
    "save_hook_config",
    "scan_anti_cheat_files",
    "scan_anti_cheat_processes",
    "score_dialogue_priority",
    "split_speaker_and_dialogue",
    "stream_config_path",
    "strip_engine_tags",
    "verify_child_process",
    "verify_target_process",
]
