"""Unit tests for backward-compatible stream, speaker, and auto-hook config persistence."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import pytest

import core.hook as hook_pkg
import core.hook.auto_hook_store as store_mod
from core.hook.auto_hook_store import (
    SavedHookConfig,
    compute_pe_fingerprint,
    is_valid_auto_hook_spec,
    legacy_stream_config_path,
    load_game_hook_config,
    load_hook_config,
    save_hook_config,
    stream_config_path,
)


def test_saved_hook_config_defaults_and_immutability() -> None:
    cfg = SavedHookConfig()
    assert cfg.dialogue_stream is None
    assert cfg.speaker_stream is None
    assert cfg.auto_hooks == ()
    assert cfg.secondary_dialogue_stream is None
    assert cfg.pe_fingerprint is None

    positional = SavedHookConfig("krkr:tjs_text", "krkr:tjs_name", ("auto:Game.exe+0x4020|rcx|utf-16-le",))
    assert positional.dialogue_stream == "krkr:tjs_text"
    assert positional.speaker_stream == "krkr:tjs_name"
    assert positional.auto_hooks == ("auto:Game.exe+0x4020|rcx|utf-16-le",)
    assert positional.secondary_dialogue_stream is None
    assert positional.pe_fingerprint is None

    with pytest.raises(FrozenInstanceError):
        cfg.dialogue_stream = "krkr:tjs_text"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.secondary_dialogue_stream = "krkr:tjs_choice"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.pe_fingerprint = "12345678:00400000"  # type: ignore[misc]


def test_stream_config_paths_match_normcase_sha256_keying(tmp_path: Path) -> None:
    upper_exe = Path(r"C:\Games\Stardew Valley\Stardew Valley.exe")
    lower_exe = Path(r"c:\games\stardew valley\stardew valley.exe")
    expected_key = hashlib.sha256(os.path.normcase(str(upper_exe)).encode("utf-8")).hexdigest()

    primary_upper = stream_config_path(tmp_path, upper_exe)
    primary_lower = stream_config_path(tmp_path, lower_exe)
    legacy_upper = legacy_stream_config_path(tmp_path, upper_exe)
    legacy_lower = legacy_stream_config_path(tmp_path, lower_exe)

    assert primary_upper == tmp_path / "config" / "text-hook" / "streams" / f"{expected_key}.json"
    assert primary_upper == primary_lower
    assert legacy_upper == tmp_path / "models" / "text-hook" / "streams" / f"{expected_key}.json"
    assert legacy_upper == legacy_lower


@pytest.mark.parametrize(
    "spec",
    [
        "auto:Game.exe+0x4020|rcx|utf-16-le",
        "auto:Stardew Valley.exe+0x14a80|rcx|utf-16-le",
        "auto:Game-Win64-Shipping.exe+0x14A8C0|rdx|UTF-16-LE",
        "auto:Notepad++.exe+0x0|arg0|utf-8",
        "auto:Foo+0x10.exe+0x0123456789abcdef|r8+0x8|utf-32-le",
        "auto:東方紅魔郷.exe+0x88100|ecx+deref|cp932",
        "auto:Engine.Core.dll+0x9f|r9+0x1a2F|CP932",
        "auto:vn.exe+0x1234|edx+0x0|Utf-8",
        "auto:vn.exe+0x1234|arg7+deref|UTF-32-LE",
        "auto:vn.exe+0x1234|stack0|utf-8",
        "auto:vn.exe+0x1234|stack7+0xffff|utf-16-le",
        "auto:Stella_of_The_End.exe+0x19dd10|rcx+off0x18|utf-8",
        "auto:Game.exe+0x4020|rdx+off0x10|cp932",
        "auto:Engine.Core.dll+0x9f|r9+off0x1a2F|UTF-8",
        "auto:Game.exe+0x4020|rcx+sso8|utf-8",
        "auto:Game.exe+0x4020|r8+sso16|utf-16-le",
        "auto:Game32.exe+0x1234|ecx+sso8|cp932",
        "auto:Game32.exe+0x1234|stack0+sso16|utf-16-le",
        "auto:DelphiVN.exe+0x4a10|eax|cp932",
        "auto:DelphiVN.exe+0x4a10|eax+0x4|utf-16-le",
        "auto:DelphiVN.exe+0x4a10|eax+0xc|cp932",
        "auto:DelphiVN.exe+0x4a10|eax+off0x10|utf-8",
        "auto:DelphiVN.exe+0x4a10|eax+sso8|cp932",
        "auto:DelphiVN.exe+0x4a10|eax+sso16|utf-16-le",
    ],
)
def test_is_valid_auto_hook_spec_accepts_valid_specs(spec: str) -> None:
    assert is_valid_auto_hook_spec(spec) is True


@pytest.mark.parametrize(
    "spec",
    [
        "",
        "krkr:tjs_text",
        "Game.exe+0x4020|rcx|utf-16-le",
        "AUTO:Game.exe+0x4020|rcx|utf-16-le",
        "auto:+0x4020|rcx|utf-16-le",
        "auto:   +0x4020|rcx|utf-16-le",
        "auto:Game\n.exe+0x4020|rcx|utf-16-le",
        "auto:Game\r.exe+0x4020|rcx|utf-16-le",
        "auto:Game\x00.exe+0x4020|rcx|utf-16-le",
        "auto:Game|Bad.exe+0x4020|rcx|utf-16-le",
        "auto:Game.exe+4020|rcx|utf-16-le",
        "auto:Game.exe+0x|rcx|utf-16-le",
        "auto:Game.exe+0X4020|rcx|utf-16-le",
        "auto:Game.exe+0x14g0|rcx|utf-16-le",
        "auto:Game.exe+0x1234567890abcdef0|rcx|utf-16-le",
        "auto:Game.exe+0x4020|rax|utf-16-le",
        "auto:Game.exe+0x4020|RCX|utf-16-le",
        "auto:Game.exe+0x4020|arg8|utf-16-le",
        "auto:Game.exe+0x4020|stack8|utf-16-le",
        "auto:Game.exe+0x4020|rcx+8|utf-16-le",
        "auto:Game.exe+0x4020|rcx+0x|utf-16-le",
        "auto:Game.exe+0x4020|rcx+0x10000|utf-16-le",
        "auto:Game.exe+0x4020|rcx+0x8+0x4|utf-16-le",
        "auto:Game.exe+0x4020|rcx+off0x12345|utf-8",
        "auto:Game.exe+0x4020|rcx+off0x|utf-8",
        "auto:Game.exe+0x4020|rcx+off|utf-8",
        "auto:Game.exe+0x4020|rcx+OFF0x18|utf-8",
        "auto:Game.exe+0x4020|rcx+sso32|utf-8",
        "auto:Game.exe+0x4020|rcx+sso|utf-8",
        "auto:Game.exe+0x4020|rcx+SSO8|utf-8",
        "auto:Game.exe+0x4020|rcx+0x8+sso8|utf-8",
        "auto:Game.exe+0x4020| rcx |utf-16-le",
        "auto:Game.exe+0x4020|rcx|utf16le",
        "auto:Game.exe+0x4020|rcx|shift_jis",
        "auto:Game.exe+0x4020|rcx| utf-8",
        "auto:Game.exe+0x4020|rcx|utf-8\n",
        "auto:Game.exe+0x4020|rcx",
        "auto:Game.exe+0x4020|rcx|utf-8|extra",
    ],
)
def test_is_valid_auto_hook_spec_rejects_malformed_specs(spec: str) -> None:
    assert is_valid_auto_hook_spec(spec) is False


def test_is_valid_auto_hook_spec_rejects_non_string_inputs() -> None:
    assert is_valid_auto_hook_spec(None) is False  # type: ignore[arg-type]
    assert is_valid_auto_hook_spec(123) is False  # type: ignore[arg-type]


def test_load_hook_config_reads_legacy_v1_json_string(tmp_path: Path) -> None:
    cfg_path = tmp_path / "legacy_v1.json"
    cfg_path.write_text(json.dumps("krkr:tjs_text"), encoding="utf-8")

    loaded = load_hook_config(cfg_path)
    assert loaded == SavedHookConfig(
        dialogue_stream="krkr:tjs_text",
        speaker_stream=None,
        auto_hooks=(),
    )


def test_load_hook_config_distinguishes_speaker_modes_and_normalizes_same_stream(tmp_path: Path) -> None:
    auto_speaker_path = tmp_path / "speaker_auto.json"
    auto_speaker_path.write_text(
        json.dumps({"dialogue": "unity:tmp_text|0x200", "speaker": None, "auto_hooks": []}),
        encoding="utf-8",
    )
    assert load_hook_config(auto_speaker_path) == SavedHookConfig(
        dialogue_stream="unity:tmp_text|0x200",
        speaker_stream=None,
        auto_hooks=(),
    )

    off_speaker_path = tmp_path / "speaker_off.json"
    off_speaker_path.write_text(
        json.dumps({"dialogue": "unity:tmp_text|0x200", "speaker": "", "auto_hooks": []}),
        encoding="utf-8",
    )
    loaded_off = load_hook_config(off_speaker_path)
    assert loaded_off is not None
    assert loaded_off.dialogue_stream == "unity:tmp_text|0x200"
    assert loaded_off.speaker_stream == ""

    empty_dialogue_off_speaker_path = tmp_path / "empty_dialogue_off_speaker.json"
    empty_dialogue_off_speaker_path.write_text(
        json.dumps({"dialogue": "", "speaker": ""}),
        encoding="utf-8",
    )
    assert load_hook_config(empty_dialogue_off_speaker_path) == SavedHookConfig(
        dialogue_stream=None,
        speaker_stream="",
        auto_hooks=(),
    )

    explicit_speaker_path = tmp_path / "speaker_explicit.json"
    explicit_speaker_path.write_text(
        json.dumps(
            {
                "dialogue": "gdi:TextOutW|Game.exe+0x120",
                "speaker": "gdi:TextOutW|Game.exe+0x100",
                "auto_hooks": ["auto:Game.exe+0x4020|rcx|utf-16-le"],
            }
        ),
        encoding="utf-8",
    )
    assert load_hook_config(explicit_speaker_path) == SavedHookConfig(
        dialogue_stream="gdi:TextOutW|Game.exe+0x120",
        speaker_stream="gdi:TextOutW|Game.exe+0x100",
        auto_hooks=("auto:Game.exe+0x4020|rcx|utf-16-le",),
    )

    same_stream_path = tmp_path / "speaker_same_as_dialogue.json"
    same_stream_path.write_text(
        json.dumps({"dialogue": "unity:tmp_text|0x200", "speaker": "unity:tmp_text|0x200"}),
        encoding="utf-8",
    )
    assert load_hook_config(same_stream_path) == SavedHookConfig(
        dialogue_stream="unity:tmp_text|0x200",
        speaker_stream=None,
        auto_hooks=(),
    )


def test_load_hook_config_deduplicates_filters_and_caps_auto_hooks_at_16(tmp_path: Path) -> None:
    valid_hooks = [f"auto:Stardew Valley.exe+0x{0x1000 + i:x}|rcx+0x8|utf-16-le" for i in range(20)]
    raw_list = [
        valid_hooks[0],
        "invalid:hook",
        123,
        None,
        valid_hooks[1],
        valid_hooks[0],  # duplicate
        *valid_hooks[2:],
    ]
    path = tmp_path / "hooks.json"
    path.write_text(
        json.dumps({"dialogue": "s1", "speaker": "s2", "auto_hooks": raw_list}),
        encoding="utf-8",
    )

    loaded = load_hook_config(path)
    assert loaded is not None
    assert loaded.auto_hooks == tuple(valid_hooks[:16])

    non_list_hooks_path = tmp_path / "string_auto_hooks.json"
    non_list_hooks_path.write_text(
        json.dumps({"dialogue": "s1", "auto_hooks": valid_hooks[0]}),
        encoding="utf-8",
    )
    assert load_hook_config(non_list_hooks_path) == SavedHookConfig(
        dialogue_stream="s1",
        speaker_stream=None,
        auto_hooks=(),
    )


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"{malformed json",
        b"\xff\xfe\x00\x00invalid-utf8",
        b'""',
        b"null",
        b"123",
        b"true",
        b'["krkr:tjs_text"]',
    ],
)
def test_load_hook_config_returns_none_on_missing_corrupt_or_wrong_root_type(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    assert load_hook_config(tmp_path / "does_not_exist.json") is None
    assert load_hook_config(tmp_path) is None

    bad_file = tmp_path / "bad.json"
    bad_file.write_bytes(raw_bytes)
    assert load_hook_config(bad_file) is None


def test_load_game_hook_config_primary_and_legacy_fallback(tmp_path: Path) -> None:
    game_exe = tmp_path / "Games" / "ATRI" / "ATRI.exe"

    # Neither primary nor legacy exists -> empty SavedHookConfig
    assert load_game_hook_config(tmp_path, game_exe) == SavedHookConfig()

    # Legacy v1 string file exists, primary missing -> falls back to legacy
    legacy_path = legacy_stream_config_path(tmp_path, game_exe)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(json.dumps("krkr:tjs_text"), encoding="utf-8")
    assert load_game_hook_config(tmp_path, game_exe) == SavedHookConfig(
        dialogue_stream="krkr:tjs_text",
        speaker_stream=None,
        auto_hooks=(),
    )

    # Primary exists -> primary wins over legacy
    primary_path = stream_config_path(tmp_path, game_exe)
    save_hook_config(
        primary_path,
        SavedHookConfig(
            dialogue_stream="krkr:tjs_text",
            speaker_stream="",
            auto_hooks=("auto:ATRI.exe+0x14a80|rcx|utf-16-le",),
        ),
    )
    assert load_game_hook_config(tmp_path, game_exe) == SavedHookConfig(
        dialogue_stream="krkr:tjs_text",
        speaker_stream="",
        auto_hooks=("auto:ATRI.exe+0x14a80|rcx|utf-16-le",),
    )

    # Primary exists on disk but is corrupt -> does NOT fall back to stale legacy, returns default
    primary_path.write_text("{corrupt", encoding="utf-8")
    assert load_game_hook_config(tmp_path, game_exe) == SavedHookConfig()


def test_save_hook_config_round_trip_atomic_overwrite_and_sanitization(tmp_path: Path) -> None:
    cfg_path = tmp_path / "nested" / "streams" / "game.json"

    # Seed with legacy v1 plain string first to test atomic overwrite
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps("legacy:stream"), encoding="utf-8")

    hooks = tuple(
        [
            "auto:Stardew Valley.exe+0x14a80|rcx|utf-16-le",
            "auto:Stardew Valley.exe+0x14a80|rcx|utf-16-le",  # duplicate
            "bad:spec",
            *[f"auto:Stardew Valley.exe+0x{0x2000 + i:x}|rdx+0x10|utf-8" for i in range(18)],
        ]
    )
    save_hook_config(
        cfg_path,
        SavedHookConfig(
            dialogue_stream="dotnet:DialogueBox",
            speaker_stream="",
            auto_hooks=hooks,
        ),
    )

    # Verify zero leftover NamedTemporaryFile files in directory
    assert [p.name for p in cfg_path.parent.iterdir()] == ["game.json"]

    raw_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw_json["dialogue"] == "dotnet:DialogueBox"
    assert raw_json["speaker"] == ""
    assert isinstance(raw_json["auto_hooks"], list)
    assert len(raw_json["auto_hooks"]) == 16
    assert raw_json["auto_hooks"][0] == "auto:Stardew Valley.exe+0x14a80|rcx|utf-16-le"

    reloaded = load_hook_config(cfg_path)
    assert reloaded == SavedHookConfig(
        dialogue_stream="dotnet:DialogueBox",
        speaker_stream="",
        auto_hooks=tuple(raw_json["auto_hooks"]),
    )

    # Verify speaker=None persists JSON null and speaker==dialogue normalizes to null
    save_hook_config(
        cfg_path,
        SavedHookConfig(
            dialogue_stream="dotnet:DialogueBox",
            speaker_stream="dotnet:DialogueBox",
            auto_hooks=(),
        ),
    )
    raw_same = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw_same == {"dialogue": "dotnet:DialogueBox", "speaker": None, "auto_hooks": []}
    assert load_hook_config(cfg_path) == SavedHookConfig(
        dialogue_stream="dotnet:DialogueBox",
        speaker_stream=None,
        auto_hooks=(),
    )


def test_saved_hook_config_secondary_dialogue_round_trip_and_backward_compat(tmp_path: Path) -> None:
    cfg_path = tmp_path / "secondary_round_trip.json"
    expected = SavedHookConfig(
        dialogue_stream="unity:TMP_Text.set_text|0x111",
        speaker_stream="unity:TMP_Text.set_text|0x333",
        auto_hooks=("auto:Game.exe+0x4020|rcx|utf-16-le",),
        secondary_dialogue_stream="unity:TMP_Text.set_text|0x222",
    )
    save_hook_config(cfg_path, expected)

    raw_saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw_saved == {
        "dialogue": "unity:TMP_Text.set_text|0x111",
        "speaker": "unity:TMP_Text.set_text|0x333",
        "auto_hooks": ["auto:Game.exe+0x4020|rcx|utf-16-le"],
        "secondary_dialogue": "unity:TMP_Text.set_text|0x222",
    }
    assert load_hook_config(cfg_path) == expected

    # None, empty string, or non-string secondary_dialogue_stream omits "secondary_dialogue" key in JSON
    for empty_secondary in (None, "", 123):
        save_hook_config(
            cfg_path,
            SavedHookConfig(
                dialogue_stream="s1",
                speaker_stream=None,
                auto_hooks=(),
                secondary_dialogue_stream=empty_secondary,  # type: ignore[arg-type]
            ),
        )
        raw_single = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert raw_single == {"dialogue": "s1", "speaker": None, "auto_hooks": []}
        assert "secondary_dialogue" not in raw_single
        reloaded = load_hook_config(cfg_path)
        assert reloaded == SavedHookConfig(
            dialogue_stream="s1",
            speaker_stream=None,
            auto_hooks=(),
            secondary_dialogue_stream=None,
        )

    # load_hook_config normalizes missing, null, empty, and non-string "secondary_dialogue" to None
    for idx, bad_val in enumerate((None, "", 42, True, ["s2"], {"id": "s2"})):
        bad_path = tmp_path / f"norm_secondary_{idx}.json"
        bad_path.write_text(
            json.dumps({"dialogue": "s1", "secondary_dialogue": bad_val, "speaker": "s3", "auto_hooks": []}),
            encoding="utf-8",
        )
        assert load_hook_config(bad_path) == SavedHookConfig(
            dialogue_stream="s1",
            speaker_stream="s3",
            auto_hooks=(),
            secondary_dialogue_stream=None,
        )


def test_saved_hook_config_pairwise_collision_sanitization(tmp_path: Path) -> None:
    # 1. secondary_dialogue == dialogue -> secondary_dialogue becomes None (dialogue wins)
    p1 = tmp_path / "collide_d_sec.json"
    p1.write_text(
        json.dumps({"dialogue": "s1", "secondary_dialogue": "s1", "speaker": "s3", "auto_hooks": []}),
        encoding="utf-8",
    )
    assert load_hook_config(p1) == SavedHookConfig(
        dialogue_stream="s1",
        speaker_stream="s3",
        auto_hooks=(),
        secondary_dialogue_stream=None,
    )
    save_hook_config(
        p1,
        SavedHookConfig(dialogue_stream="s1", secondary_dialogue_stream="s1", speaker_stream="s3"),
    )
    assert json.loads(p1.read_text(encoding="utf-8")) == {
        "dialogue": "s1",
        "speaker": "s3",
        "auto_hooks": [],
    }

    # 2. speaker == secondary_dialogue -> speaker becomes None (secondary_dialogue wins)
    p2 = tmp_path / "collide_sec_spk.json"
    p2.write_text(
        json.dumps({"dialogue": "s1", "secondary_dialogue": "s2", "speaker": "s2", "auto_hooks": []}),
        encoding="utf-8",
    )
    assert load_hook_config(p2) == SavedHookConfig(
        dialogue_stream="s1",
        speaker_stream=None,
        auto_hooks=(),
        secondary_dialogue_stream="s2",
    )
    save_hook_config(
        p2,
        SavedHookConfig(dialogue_stream="s1", secondary_dialogue_stream="s2", speaker_stream="s2"),
    )
    assert json.loads(p2.read_text(encoding="utf-8")) == {
        "dialogue": "s1",
        "speaker": None,
        "auto_hooks": [],
        "secondary_dialogue": "s2",
    }

    # 3. speaker == secondary_dialogue even when dialogue is None
    p3 = tmp_path / "collide_sec_spk_no_d.json"
    p3.write_text(
        json.dumps({"dialogue": None, "secondary_dialogue": "s2", "speaker": "s2", "auto_hooks": []}),
        encoding="utf-8",
    )
    assert load_hook_config(p3) == SavedHookConfig(
        dialogue_stream=None,
        speaker_stream=None,
        auto_hooks=(),
        secondary_dialogue_stream="s2",
    )
    save_hook_config(
        p3,
        SavedHookConfig(dialogue_stream=None, secondary_dialogue_stream="s2", speaker_stream="s2"),
    )
    assert json.loads(p3.read_text(encoding="utf-8")) == {
        "dialogue": None,
        "speaker": None,
        "auto_hooks": [],
        "secondary_dialogue": "s2",
    }

    # 4. speaker == dialogue while secondary_dialogue is distinct -> speaker becomes None, secondary kept
    p4 = tmp_path / "collide_d_spk_with_sec.json"
    p4.write_text(
        json.dumps({"dialogue": "s1", "secondary_dialogue": "s2", "speaker": "s1", "auto_hooks": []}),
        encoding="utf-8",
    )
    assert load_hook_config(p4) == SavedHookConfig(
        dialogue_stream="s1",
        speaker_stream=None,
        auto_hooks=(),
        secondary_dialogue_stream="s2",
    )
    save_hook_config(
        p4,
        SavedHookConfig(dialogue_stream="s1", secondary_dialogue_stream="s2", speaker_stream="s1"),
    )
    assert json.loads(p4.read_text(encoding="utf-8")) == {
        "dialogue": "s1",
        "speaker": None,
        "auto_hooks": [],
        "secondary_dialogue": "s2",
    }

    # 5. Three-way collision: dialogue == secondary_dialogue == speaker == "s1"
    p5 = tmp_path / "collide_all_three.json"
    p5.write_text(
        json.dumps({"dialogue": "s1", "secondary_dialogue": "s1", "speaker": "s1", "auto_hooks": []}),
        encoding="utf-8",
    )
    assert load_hook_config(p5) == SavedHookConfig(
        dialogue_stream="s1",
        speaker_stream=None,
        auto_hooks=(),
        secondary_dialogue_stream=None,
    )
    save_hook_config(
        p5,
        SavedHookConfig(dialogue_stream="s1", secondary_dialogue_stream="s1", speaker_stream="s1"),
    )
    assert json.loads(p5.read_text(encoding="utf-8")) == {
        "dialogue": "s1",
        "speaker": None,
        "auto_hooks": [],
    }

    # 6. Explicit speaker == "" (Speaker Off) preserved across all dialogue / secondary combinations
    for idx, (dlg, sec) in enumerate((("s1", "s2"), ("s1", None), (None, "s2"), (None, None), ("", ""))):
        p_off = tmp_path / f"speaker_off_{idx}.json"
        p_off.write_text(
            json.dumps({"dialogue": dlg, "secondary_dialogue": sec, "speaker": "", "auto_hooks": []}),
            encoding="utf-8",
        )
        expected_dlg = dlg if dlg else None
        expected_sec = sec if sec else None
        assert load_hook_config(p_off) == SavedHookConfig(
            dialogue_stream=expected_dlg,
            speaker_stream="",
            auto_hooks=(),
            secondary_dialogue_stream=expected_sec,
        )
        save_hook_config(
            p_off,
            SavedHookConfig(
                dialogue_stream=dlg,
                secondary_dialogue_stream=sec,
                speaker_stream="",
            ),
        )
        raw_off = json.loads(p_off.read_text(encoding="utf-8"))
        assert raw_off["speaker"] == ""
        assert raw_off["dialogue"] == expected_dlg
        if expected_sec is None:
            assert "secondary_dialogue" not in raw_off
        else:
            assert raw_off["secondary_dialogue"] == expected_sec


def _make_minimal_pe(
    *,
    pe32_plus: bool = True,
    timestamp: int = 0x65A1B2C3,
    size_of_image: int = 0x00480000,
    opt_size: int | None = None,
    magic: int | None = None,
    pe_off: int = 0x80,
) -> bytes:
    actual_opt_size = (0xF0 if pe32_plus else 0xE0) if opt_size is None else opt_size
    actual_magic = (0x020B if pe32_plus else 0x010B) if magic is None else magic
    machine = 0x8664 if pe32_plus else 0x014C
    total_len = max(0x200, pe_off + 24 + max(actual_opt_size, 64))
    buf = bytearray(total_len)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    struct.pack_into(
        "<HHIIIHH",
        buf,
        pe_off + 4,
        machine,
        1,
        timestamp,
        0,
        0,
        actual_opt_size,
        0x0002,
    )
    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, actual_magic)
    if opt_off + 60 <= len(buf):
        struct.pack_into("<I", buf, opt_off + 56, size_of_image)
    return bytes(buf)


def test_compute_pe_fingerprint_exports_and_parses_pe32_pe32_plus_and_invalid_files(
    tmp_path: Path,
) -> None:
    assert "compute_pe_fingerprint" in store_mod.__all__
    assert "compute_pe_fingerprint" in hook_pkg.__all__
    assert getattr(hook_pkg, "compute_pe_fingerprint", None) is compute_pe_fingerprint

    pe32_exe = tmp_path / "game32.exe"
    pe32_exe.write_bytes(
        _make_minimal_pe(pe32_plus=False, timestamp=0x65A1B2C3, size_of_image=0x00240000)
    )
    assert compute_pe_fingerprint(pe32_exe) == "65a1b2c3:00240000"

    pe64_exe = tmp_path / "game64.exe"
    pe64_exe.write_bytes(
        _make_minimal_pe(pe32_plus=True, timestamp=0x0000000F, size_of_image=0x01A8C000)
    )
    assert compute_pe_fingerprint(pe64_exe) == "0000000f:01a8c000"

    real_py_fp = compute_pe_fingerprint(Path(sys.executable))
    assert real_py_fp is not None
    assert len(real_py_fp) == 17 and real_py_fp[8] == ":"
    assert real_py_fp == real_py_fp.lower()

    # Missing, directory, non-PE, truncated, bad magic, opt_size < 60, or size_of_image == 0 -> None
    assert compute_pe_fingerprint(tmp_path / "missing.exe") is None
    assert compute_pe_fingerprint(tmp_path) is None

    stub = tmp_path / "stub.exe"
    stub.write_bytes(b"stub")
    assert compute_pe_fingerprint(stub) is None

    bad_nt = tmp_path / "bad_nt.exe"
    raw_bad_nt = bytearray(_make_minimal_pe())
    raw_bad_nt[0x80:0x84] = b"PX\x00\x00"
    bad_nt.write_bytes(bytes(raw_bad_nt))
    assert compute_pe_fingerprint(bad_nt) is None

    bad_pe_off = tmp_path / "bad_pe_off.exe"
    raw_bad_off = bytearray(_make_minimal_pe())
    struct.pack_into("<I", raw_bad_off, 0x3C, 0x10000)
    bad_pe_off.write_bytes(bytes(raw_bad_off))
    assert compute_pe_fingerprint(bad_pe_off) is None

    short_opt = tmp_path / "short_opt.exe"
    short_opt.write_bytes(_make_minimal_pe(opt_size=59))
    assert compute_pe_fingerprint(short_opt) is None

    truncated_opt = tmp_path / "truncated_opt.exe"
    truncated_opt.write_bytes(_make_minimal_pe(pe_off=0x40)[: 0x40 + 24 + 58])
    assert compute_pe_fingerprint(truncated_opt) is None

    bad_magic = tmp_path / "rom_magic.exe"
    bad_magic.write_bytes(_make_minimal_pe(magic=0x0107))
    assert compute_pe_fingerprint(bad_magic) is None

    zero_img = tmp_path / "zero_image.exe"
    zero_img.write_bytes(_make_minimal_pe(size_of_image=0))
    assert compute_pe_fingerprint(zero_img) is None


def test_saved_hook_config_pe_fingerprint_conditional_json_and_normalization(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "fp_round_trip.json"
    save_hook_config(
        cfg_path,
        SavedHookConfig(
            dialogue_stream="auto:Game.exe+0x4020|rcx+sso8|utf-8",
            speaker_stream=None,
            auto_hooks=("auto:Game.exe+0x4020|rcx+sso8|utf-8",),
            pe_fingerprint="65A1B2C3:00480000",
        ),
    )
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw == {
        "dialogue": "auto:Game.exe+0x4020|rcx+sso8|utf-8",
        "speaker": None,
        "auto_hooks": ["auto:Game.exe+0x4020|rcx+sso8|utf-8"],
        "pe_fingerprint": "65a1b2c3:00480000",
    }
    assert load_hook_config(cfg_path) == SavedHookConfig(
        dialogue_stream="auto:Game.exe+0x4020|rcx+sso8|utf-8",
        speaker_stream=None,
        auto_hooks=("auto:Game.exe+0x4020|rcx+sso8|utf-8",),
        pe_fingerprint="65a1b2c3:00480000",
    )

    # Uppercase pe_fingerprint on disk normalizes to lowercase on load
    cfg_path.write_text(
        json.dumps(
            {
                "dialogue": "s1",
                "speaker": None,
                "auto_hooks": [],
                "pe_fingerprint": "ABCDEF01:00100000",
            }
        ),
        encoding="utf-8",
    )
    assert load_hook_config(cfg_path) == SavedHookConfig(
        dialogue_stream="s1",
        speaker_stream=None,
        auto_hooks=(),
        pe_fingerprint="abcdef01:00100000",
    )

    # None or malformed pe_fingerprint is omitted from serialized JSON and normalized to None on load
    for bad_fp in (None, "", "bad", "1234:5678", "65a1b2c3:0048000g", "65a1b2c3:00480000\n", 123):
        save_hook_config(
            cfg_path,
            SavedHookConfig(
                dialogue_stream="s1",
                speaker_stream=None,
                auto_hooks=(),
                pe_fingerprint=bad_fp,  # type: ignore[arg-type]
            ),
        )
        raw_no_fp = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert raw_no_fp == {"dialogue": "s1", "speaker": None, "auto_hooks": []}
        assert "pe_fingerprint" not in raw_no_fp

        cfg_path.write_text(
            json.dumps({"dialogue": "s1", "speaker": None, "auto_hooks": [], "pe_fingerprint": bad_fp}),
            encoding="utf-8",
        )
        assert load_hook_config(cfg_path) == SavedHookConfig(
            dialogue_stream="s1",
            speaker_stream=None,
            auto_hooks=(),
            pe_fingerprint=None,
        )


def test_load_game_hook_config_self_heals_stale_auto_hooks_on_pe_update(tmp_path: Path) -> None:
    game_dir = tmp_path / "Games" / "Stella"
    game_dir.mkdir(parents=True)
    game_exe = game_dir / "Stella_of_The_End.exe"
    game_exe.write_bytes(_make_minimal_pe(timestamp=0x11111111, size_of_image=0x00500000))
    fp_v1 = compute_pe_fingerprint(game_exe)
    assert fp_v1 == "11111111:00500000"

    cfg_path = stream_config_path(tmp_path, game_exe)
    hook_a = "auto:Stella_of_The_End.exe+0x19dd10|rcx+off0x18|utf-8"
    hook_b = "auto:Stella_of_The_End.exe+0x204000|rdx+sso8|utf-8"
    saved_v1 = SavedHookConfig(
        dialogue_stream=hook_a,
        secondary_dialogue_stream="artemis:ast_text",
        speaker_stream=hook_b,
        auto_hooks=(hook_a, hook_b),
        pe_fingerprint=fp_v1,
    )
    save_hook_config(cfg_path, saved_v1)

    # Matching binary -> full config preserved
    assert load_game_hook_config(tmp_path, game_exe) == saved_v1

    # Missing / temporarily unreadable binary -> current_fp is None -> does NOT wipe saved config
    missing_exe = game_dir / "Stella_of_The_End.exe"
    game_exe.unlink()
    assert load_game_hook_config(tmp_path, missing_exe) == saved_v1

    # Patched binary (changed TimeDateStamp or SizeOfImage) -> drops auto_hooks & "auto:" streams,
    # preserves non-"auto:" stream ("artemis:ast_text") and updates pe_fingerprint to current_fp
    game_exe.write_bytes(_make_minimal_pe(timestamp=0x22222222, size_of_image=0x00520000))
    fp_v2 = compute_pe_fingerprint(game_exe)
    assert fp_v2 == "22222222:00520000"
    assert load_game_hook_config(tmp_path, game_exe) == SavedHookConfig(
        dialogue_stream=None,
        secondary_dialogue_stream="artemis:ast_text",
        speaker_stream=None,
        auto_hooks=(),
        pe_fingerprint=fp_v2,
    )

    # Non-"auto:" dialogue_stream and explicit speaker="" Off sentinel are preserved on mismatch
    save_hook_config(
        cfg_path,
        SavedHookConfig(
            dialogue_stream="artemis:ast_text",
            secondary_dialogue_stream=hook_a,
            speaker_stream="",
            auto_hooks=(hook_a,),
            pe_fingerprint=fp_v1,
        ),
    )
    assert load_game_hook_config(tmp_path, game_exe) == SavedHookConfig(
        dialogue_stream="artemis:ast_text",
        secondary_dialogue_stream=None,
        speaker_stream="",
        auto_hooks=(),
        pe_fingerprint=fp_v2,
    )

    # Legacy config without pe_fingerprint -> preserved unchanged even against real PE binary
    save_hook_config(
        cfg_path,
        SavedHookConfig(
            dialogue_stream=hook_a,
            speaker_stream="",
            auto_hooks=(hook_a,),
            pe_fingerprint=None,
        ),
    )
    assert load_game_hook_config(tmp_path, game_exe) == SavedHookConfig(
        dialogue_stream=hook_a,
        speaker_stream="",
        auto_hooks=(hook_a,),
        pe_fingerprint=None,
    )


def test_live_text_hook_session_persists_pe_fingerprint_for_auto_hooks_on_real_pe(
    tmp_path: Path,
) -> None:
    from unittest.mock import Mock
    from core.live import live_text_hook

    pe_exe = tmp_path / "RealGame.exe"
    pe_exe.write_bytes(_make_minimal_pe(timestamp=0x66001122, size_of_image=0x00300000))
    expected_fp = "66001122:00300000"
    cfg_path = stream_config_path(tmp_path, pe_exe.resolve())

    session = live_text_hook.LiveTextHookSession(
        tmp_path, Mock(pid=7), Mock(), game_path=pe_exe
    )
    try:
        with session._condition:
            session._stream_path = cfg_path
            hook_spec = "auto:RealGame.exe+0x4020|rcx+sso8|utf-8"
            session._save_stream_config_locked(
                dialogue_stream=hook_spec,
                auto_hooks=(hook_spec,),
            )
        raw_with_hooks = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert raw_with_hooks["pe_fingerprint"] == expected_fp
        assert load_game_hook_config(tmp_path, pe_exe.resolve()).pe_fingerprint == expected_fp

        with session._condition:
            session._save_stream_config_locked(
                dialogue_stream="artemis:ast_text",
                auto_hooks=(),
            )
        raw_without_hooks = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert "pe_fingerprint" not in raw_without_hooks
    finally:
        session.close()
