"""Unit tests for backward-compatible stream, speaker, and auto-hook config persistence."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import json
import os
from pathlib import Path

import pytest

from core.hook.auto_hook_store import (
    SavedHookConfig,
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

    positional = SavedHookConfig("krkr:tjs_text", "krkr:tjs_name", ("auto:Game.exe+0x4020|rcx|utf-16-le",))
    assert positional.dialogue_stream == "krkr:tjs_text"
    assert positional.speaker_stream == "krkr:tjs_name"
    assert positional.auto_hooks == ("auto:Game.exe+0x4020|rcx|utf-16-le",)
    assert positional.secondary_dialogue_stream is None

    with pytest.raises(FrozenInstanceError):
        cfg.dialogue_stream = "krkr:tjs_text"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.secondary_dialogue_stream = "krkr:tjs_choice"  # type: ignore[misc]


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
