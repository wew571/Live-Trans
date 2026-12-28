"""Unit tests for passive game engine classification and PE import probing."""

from __future__ import annotations

from ctypes import wintypes
import ctypes
from pathlib import Path
import os
import shutil
import struct
import subprocess
import sys

import pytest

import core.hook.detector as detector_mod
from core.hook.detector import (
    EngineProfile,
    detect_engine,
    find_chromium_renderer_pids,
    has_pe_cli_header,
    has_win32_text_or_dynamic_imports,
)


def _build_pe_bytes(
    *,
    pe32_plus: bool = True,
    imports: list[tuple[str, list[str | int]]] | None = None,
    use_original_first_thunk: bool = True,
    cli_header: bool | tuple[int, int] = False,
    num_rva_and_sizes: int = 16,
) -> bytes:
    """Build a minimal valid PE32 or PE32+ image with optional import table and CLI header."""
    buf = bytearray(0x800)
    buf[0:2] = b"MZ"
    pe_off = 0x40
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"

    machine = 0x8664 if pe32_plus else 0x014C
    opt_size = 0xF0 if pe32_plus else 0xE0
    struct.pack_into("<HHIIIHH", buf, pe_off + 4, machine, 1, 0, 0, 0, opt_size, 0x0002)

    opt_off = pe_off + 24
    magic = 0x020B if pe32_plus else 0x010B
    struct.pack_into("<H", buf, opt_off, magic)
    num_rva_off = opt_off + (108 if pe32_plus else 92)
    struct.pack_into("<I", buf, num_rva_off, num_rva_and_sizes)

    sec_off = opt_off + opt_size
    sec_va = 0x1000
    sec_raw_ptr = 0x200
    sec_raw_size = 0x600
    buf[sec_off : sec_off + 8] = b".rdata\x00\x00"
    struct.pack_into("<IIII", buf, sec_off + 8, sec_raw_size, sec_va, sec_raw_size, sec_raw_ptr)
    struct.pack_into("<I", buf, sec_off + 36, 0x40000040)

    def _to_rva(file_off: int) -> int:
        return sec_va + (file_off - sec_raw_ptr)

    cursor = sec_raw_ptr

    if imports:
        dd1_off = opt_off + (120 if pe32_plus else 104)
        desc_table_size = (len(imports) + 1) * 20
        struct.pack_into("<II", buf, dd1_off, sec_va, desc_table_size)

        cursor = sec_raw_ptr + desc_table_size
        thunk_fmt = "<Q" if pe32_plus else "<I"
        thunk_size = 8 if pe32_plus else 4
        ordinal_flag = 0x8000000000000000 if pe32_plus else 0x80000000

        for idx, (dll_name, symbols) in enumerate(imports):
            dll_bytes = dll_name.encode("ascii") + b"\x00"
            name_off = cursor
            buf[name_off : name_off + len(dll_bytes)] = dll_bytes
            cursor += len(dll_bytes)
            if cursor % 2:
                cursor += 1

            thunk_entries: list[int] = []
            for sym in symbols:
                if isinstance(sym, int):
                    thunk_entries.append(ordinal_flag | sym)
                else:
                    hn_bytes = struct.pack("<H", 0) + sym.encode("ascii") + b"\x00"
                    hn_off = cursor
                    buf[hn_off : hn_off + len(hn_bytes)] = hn_bytes
                    cursor += len(hn_bytes)
                    if cursor % 2:
                        cursor += 1
                    thunk_entries.append(_to_rva(hn_off))
            thunk_entries.append(0)

            if cursor % thunk_size:
                cursor += thunk_size - (cursor % thunk_size)
            thunk_off = cursor
            for entry in thunk_entries:
                struct.pack_into(thunk_fmt, buf, cursor, entry)
                cursor += thunk_size

            thunk_rva = _to_rva(thunk_off)
            oft_rva = thunk_rva if use_original_first_thunk else 0
            ft_rva = thunk_rva
            desc_off = sec_raw_ptr + idx * 20
            struct.pack_into("<IIIII", buf, desc_off, oft_rva, 0, 0, _to_rva(name_off), ft_rva)

    if cli_header:
        if cursor % 8:
            cursor += 8 - (cursor % 8)
        dd14_off = opt_off + (224 if pe32_plus else 208)
        if isinstance(cli_header, tuple):
            cli_rva, cli_size = cli_header
        else:
            cli_rva = _to_rva(cursor)
            cli_size = 72
            struct.pack_into("<IHH", buf, cursor, 72, 2, 5)
            cursor += 72
        struct.pack_into("<II", buf, dd14_off, cli_rva, cli_size)

    assert cursor <= len(buf)
    return bytes(buf)


def test_detects_modern_v2_engines_with_layered_scripts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unity_expected = EngineProfile(
        "unity",
        "Unity",
        ("unity.js", "auto_discover.js"),
        None,
        False,
    )
    unity_dll_dir = tmp_path / "unity_dll"
    unity_dll_dir.mkdir()
    unity_dll_exe = unity_dll_dir / "Game.exe"
    unity_dll_exe.write_bytes(b"stub")
    (unity_dll_dir / "UnityPlayer.dll").write_bytes(b"stub")
    (unity_dll_dir / "MonoBleedingEdge").mkdir()
    assert detect_engine(unity_dll_exe) == unity_expected

    unity_il2cpp_dir = tmp_path / "unity_il2cpp"
    unity_il2cpp_dir.mkdir()
    unity_il2cpp_exe = unity_il2cpp_dir / "MyVN.exe"
    unity_il2cpp_exe.write_bytes(b"stub")
    (unity_il2cpp_dir / "GameAssembly.dll").write_bytes(b"stub")
    assert detect_engine(unity_il2cpp_exe) == unity_expected

    unity_managed_dir = tmp_path / "unity_managed"
    (unity_managed_dir / "Novel_Data" / "Managed").mkdir(parents=True)
    unity_managed_exe = unity_managed_dir / "Novel.exe"
    unity_managed_exe.write_bytes(b"stub")
    assert detect_engine(unity_managed_exe) == unity_expected

    unreal_expected = EngineProfile(
        "unreal",
        "Unreal Engine",
        ("unreal.js", "auto_discover.js"),
        None,
        False,
    )
    unreal_root = tmp_path / "steamapps" / "common" / "StellarVN"
    (unreal_root / "Engine" / "Binaries" / "ThirdParty").mkdir(parents=True)
    (unreal_root / "Stellar" / "Content" / "Paks").mkdir(parents=True)
    (unreal_root / "Stellar" / "Content" / "Paks" / "pakchunk0-WindowsNoEditor.pak").write_bytes(b"pak")
    unreal_shipping_dir = unreal_root / "Stellar" / "Binaries" / "Win64"
    unreal_shipping_dir.mkdir(parents=True)
    unreal_shipping_exe = unreal_shipping_dir / "Stellar-Win64-Shipping.exe"
    unreal_shipping_exe.write_bytes(b"stub")
    assert detect_engine(unreal_shipping_exe) == unreal_expected
    monkeypatch.chdir(unreal_root / "Stellar" / "Binaries")
    assert detect_engine(Path("Win64/Stellar-Win64-Shipping.exe")) == unreal_expected
    unreal_launcher_exe = unreal_root / "Stellar.exe"
    unreal_launcher_exe.write_bytes(b"stub")
    assert detect_engine(unreal_launcher_exe) == unreal_expected

    unreal_bp_root = tmp_path / "games" / "BlueprintVN"
    unreal_bp_bin = unreal_bp_root / "Engine" / "Binaries" / "Win64"
    unreal_bp_bin.mkdir(parents=True)
    (unreal_bp_root / "Content" / "Paks").mkdir(parents=True)
    (unreal_bp_root / "Content" / "Paks" / "BlueprintVN-WindowsNoEditor.pak").write_bytes(b"pak")
    unreal_bp_exe = unreal_bp_bin / "UE4Game-Win64-Shipping.exe"
    unreal_bp_exe.write_bytes(b"stub")
    assert detect_engine(unreal_bp_exe) == unreal_expected

    godot_expected = EngineProfile(
        "godot",
        "Godot",
        ("godot.js", "auto_discover.js"),
        None,
        False,
    )
    godot_dir = tmp_path / "godot_vn"
    godot_dir.mkdir()
    godot_exe = godot_dir / "IndieVN.exe"
    godot_exe.write_bytes(b"stub")
    (godot_dir / "IndieVN.pck").write_bytes(b"GDPC\x02\x00\x00\x00payload")
    assert detect_engine(godot_exe) == godot_expected

    godot_dotnet_expected = EngineProfile(
        "godot",
        "Godot",
        ("godot.js", "dotnet.js", "auto_discover.js"),
        None,
        False,
    )
    godot_cs_dir = tmp_path / "godot_csharp_data"
    (godot_cs_dir / "data_IndieCS_windows_x86_64").mkdir(parents=True)
    (godot_cs_dir / "data_IndieCS_windows_x86_64" / "GodotSharp.dll").write_bytes(b"stub")
    godot_cs_exe = godot_cs_dir / "IndieCS.exe"
    godot_cs_exe.write_bytes(b"stub")
    (godot_cs_dir / "IndieCS.pck").write_bytes(b"GDPC\x03\x00\x00\x00payload")
    assert detect_engine(godot_cs_exe) == godot_dotnet_expected

    godot_coreclr_dir = tmp_path / "godot_coreclr_root"
    godot_coreclr_dir.mkdir()
    godot_coreclr_exe = godot_coreclr_dir / "Godot4Net.exe"
    godot_coreclr_exe.write_bytes(b"stub")
    (godot_coreclr_dir / "Godot4Net.pck").write_bytes(b"GDPC\x03\x00\x00\x00payload")
    (godot_coreclr_dir / "coreclr.dll").write_bytes(b"stub")
    assert detect_engine(godot_coreclr_exe) == godot_dotnet_expected

    godot_mono_dir = tmp_path / "godot3_mono"
    (godot_mono_dir / "MonoBleedingEdge").mkdir(parents=True)
    godot_mono_exe = godot_mono_dir / "Godot3Mono.exe"
    godot_mono_exe.write_bytes(b"stub")
    (godot_mono_dir / "Godot3Mono.pck").write_bytes(b"GDPC\x02\x00\x00\x00payload")
    assert detect_engine(godot_mono_exe) == godot_dotnet_expected

    # CRITICAL: SiglusEngine Scene.pck lacks b"GDPC" magic and must NOT be classified as Godot.
    siglus_dir = tmp_path / "siglus_vn"
    siglus_dir.mkdir()
    siglus_exe = siglus_dir / "SiglusEngine.exe"
    siglus_exe.write_bytes(_build_pe_bytes(imports=[("GDI32.dll", ["TextOutW"])]))
    (siglus_dir / "Scene.pck").write_bytes(b"\x00\x01\x02\x03siglus-scene-archive")
    siglus_profile = detect_engine(siglus_exe)
    assert siglus_profile.engine_id != "godot"
    assert siglus_profile == EngineProfile(
        "siglus",
        "SiglusEngine",
        ("siglus.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )


def test_detects_nwjs_and_electron_webview_with_child_renderer_flag(tmp_path: Path) -> None:
    webview_expected = EngineProfile(
        "webview",
        "NW.js / Electron",
        ("webview.js", "auto_discover.js"),
        None,
        True,
    )

    nw_dir = tmp_path / "rpg_maker_mz"
    nw_dir.mkdir()
    nw_exe = nw_dir / "Game.exe"
    nw_exe.write_bytes(b"stub")
    (nw_dir / "nw.dll").write_bytes(b"stub")
    assert detect_engine(nw_exe) == webview_expected

    nw_elf_dir = tmp_path / "rpg_maker_mv_elf"
    nw_elf_dir.mkdir()
    nw_elf_exe = nw_elf_dir / "Game.exe"
    nw_elf_exe.write_bytes(b"stub")
    (nw_elf_dir / "nw_elf.dll").write_bytes(b"stub")
    assert detect_engine(nw_elf_exe) == webview_expected

    electron_asar_dir = tmp_path / "tyrano_electron_asar"
    (electron_asar_dir / "resources").mkdir(parents=True)
    (electron_asar_dir / "v8_context_snapshot.bin").write_bytes(b"v8")
    (electron_asar_dir / "resources" / "app.asar").write_bytes(b"asar")
    electron_asar_exe = electron_asar_dir / "TyranoVN.exe"
    electron_asar_exe.write_bytes(b"stub")
    assert detect_engine(electron_asar_exe) == webview_expected

    electron_app_dir = tmp_path / "electron_unpacked_app"
    (electron_app_dir / "resources" / "app").mkdir(parents=True)
    (electron_app_dir / "chrome_100_percent.pak").write_bytes(b"pak")
    electron_app_exe = electron_app_dir / "VisualNovel.exe"
    electron_app_exe.write_bytes(b"stub")
    assert detect_engine(electron_app_exe) == webview_expected

    electron_locales_dir = tmp_path / "electron_locales_pak"
    (electron_locales_dir / "locales").mkdir(parents=True)
    (electron_locales_dir / "chrome_100_percent.pak").write_bytes(b"pak")
    (electron_locales_dir / "resources.pak").write_bytes(b"pak")
    electron_locales_exe = electron_locales_dir / "WebVN.exe"
    electron_locales_exe.write_bytes(b"stub")
    assert detect_engine(electron_locales_exe) == webview_expected

    electron_license_dir = tmp_path / "electron_license"
    electron_license_dir.mkdir()
    (electron_license_dir / "v8_context_snapshot.bin").write_bytes(b"v8")
    (electron_license_dir / "LICENSE.electron.txt").write_bytes(b"MIT")
    electron_license_exe = electron_license_dir / "App.exe"
    electron_license_exe.write_bytes(b"stub")
    assert detect_engine(electron_license_exe) == webview_expected

    # Loose chrome_100_percent.pak without Electron/Chromium app bundle markers must not false-positive
    non_webview_dir = tmp_path / "loose_pak_native"
    non_webview_dir.mkdir()
    (non_webview_dir / "chrome_100_percent.pak").write_bytes(b"pak")
    non_webview_exe = non_webview_dir / "NativeGame.exe"
    non_webview_exe.write_bytes(_build_pe_bytes(imports=[("GDI32.dll", ["TextOutW"])]))
    assert detect_engine(non_webview_exe).engine_id == "unknown_gdi"


def test_detects_dotnet_coreclr_monogame_and_pe_cli_assemblies(tmp_path: Path) -> None:
    dotnet_expected = EngineProfile(
        "dotnet",
        ".NET / MonoGame",
        ("dotnet.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # PE32 and PE32+ CLI header checks
    pe32_cli = tmp_path / "managed32.exe"
    pe32_cli.write_bytes(_build_pe_bytes(pe32_plus=False, cli_header=True))
    assert has_pe_cli_header(pe32_cli) is True
    assert detect_engine(pe32_cli) == dotnet_expected

    pe64_cli = tmp_path / "managed64.exe"
    pe64_cli.write_bytes(_build_pe_bytes(pe32_plus=True, cli_header=True))
    assert has_pe_cli_header(pe64_cli) is True
    assert detect_engine(pe64_cli) == dotnet_expected

    # Invalid CLI headers: size < 72, invalid RVA, or insufficient NumberOfRvaAndSizes
    too_small_cli = tmp_path / "cli_short.exe"
    too_small_cli.write_bytes(_build_pe_bytes(pe32_plus=True, cli_header=(0x1000, 71)))
    assert has_pe_cli_header(too_small_cli) is False

    bad_rva_cli = tmp_path / "cli_bad_rva.exe"
    bad_rva_cli.write_bytes(_build_pe_bytes(pe32_plus=True, cli_header=(0x9000, 72)))
    assert has_pe_cli_header(bad_rva_cli) is False

    few_dirs_cli = tmp_path / "cli_few_dirs.exe"
    few_dirs_cli.write_bytes(
        _build_pe_bytes(pe32_plus=True, cli_header=(0x1000, 72), num_rva_and_sizes=14)
    )
    assert has_pe_cli_header(few_dirs_cli) is False

    # .bss section with SizeOfRawData == 0 must not pass CLI header check
    bss_cli_raw = bytearray(_build_pe_bytes(pe32_plus=True, cli_header=True))
    bss_sec_off = 0x40 + 24 + 0xF0
    struct.pack_into("<I", bss_cli_raw, bss_sec_off + 16, 0)
    bss_cli_pe = tmp_path / "cli_bss_zero_raw.exe"
    bss_cli_pe.write_bytes(bytes(bss_cli_raw))
    assert has_pe_cli_header(bss_cli_pe) is False

    # Real Windows .NET Framework managed assemblies (mscorlib.dll / MSBuild.exe) carry CLI headers
    win_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    fx_dir = win_root / "Microsoft.NET" / "Framework64" / "v4.0.30319"
    mscorlib_dll = fx_dir / "mscorlib.dll"
    if mscorlib_dll.is_file():
        assert has_pe_cli_header(mscorlib_dll) is True
    msbuild_exe = fx_dir / "MSBuild.exe"
    if msbuild_exe.is_file():
        assert has_pe_cli_header(msbuild_exe) is True

    # Native apphost Game.exe + managed Game.dll (e.g. .NET 6+ published app)
    apphost_dir = tmp_path / "apphost_game"
    apphost_dir.mkdir()
    apphost_exe = apphost_dir / "ValleyGame.exe"
    apphost_exe.write_bytes(_build_pe_bytes(pe32_plus=True, imports=[("USER32.dll", ["CreateWindowExW"])]))
    apphost_dll = apphost_dir / "ValleyGame.dll"
    apphost_dll.write_bytes(_build_pe_bytes(pe32_plus=True, cli_header=True))
    assert has_pe_cli_header(apphost_exe) is False
    assert has_pe_cli_header(apphost_dll) is True
    assert detect_engine(apphost_exe) == dotnet_expected

    # File-marker detections: coreclr.dll, hostfxr.dll, <stem>.runtimeconfig.json, MonoGame, FNA, XNA
    for idx, marker_name in enumerate(
        (
            "coreclr.dll",
            "hostfxr.dll",
            "FarmSim.runtimeconfig.json",
            "MonoGame.Framework.dll",
            "FNA.dll",
            "Microsoft.Xna.Framework.dll",
        )
    ):
        marker_dir = tmp_path / f"dotnet_marker_{idx}"
        marker_dir.mkdir()
        marker_exe = marker_dir / "FarmSim.exe"
        marker_exe.write_bytes(b"stub")
        (marker_dir / marker_name).write_bytes(b"stub")
        assert detect_engine(marker_exe) == dotnet_expected


_STARDEW_STEAM_EXE = Path(r"D:\SteamLibrary\steamapps\common\Stardew Valley\Stardew Valley.exe")


@pytest.mark.skipif(
    not _STARDEW_STEAM_EXE.is_file(),
    reason="Local Stardew Valley Steam installation not present",
)
def test_detects_local_stardew_valley_steam_install_as_dotnet() -> None:
    assert has_pe_cli_header(_STARDEW_STEAM_EXE.with_suffix(".dll")) is True
    assert detect_engine(_STARDEW_STEAM_EXE) == EngineProfile(
        "dotnet",
        ".NET / MonoGame",
        ("dotnet.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )


def test_classifies_v1_classic_engines_to_exact_script_bundles(tmp_path: Path) -> None:
    renpy_expected = EngineProfile("renpy", "Ren'Py", ("renpy.js", "auto_discover.js"), None)

    renpy_root = tmp_path / "renpy_game"
    (renpy_root / "renpy").mkdir(parents=True)
    (renpy_root / "game").mkdir(parents=True)
    (renpy_root / "game" / "archive.rpa").write_bytes(b"RPA-3.0 ")
    renpy_root_exe = renpy_root / "DokiGame.exe"
    renpy_root_exe.write_bytes(b"stub")
    assert detect_engine(renpy_root_exe) == renpy_expected

    renpy_sub_dir = renpy_root / "lib" / "py3-windows-x86_64"
    renpy_sub_dir.mkdir(parents=True)
    renpy_sub_exe = renpy_sub_dir / "game.exe"
    renpy_sub_exe.write_bytes(b"stub")
    (renpy_sub_dir / "python39.dll").write_bytes(b"stub")
    assert detect_engine(renpy_sub_exe) == renpy_expected

    renpy_lib_only = tmp_path / "renpy_lib_only"
    (renpy_lib_only / "lib").mkdir(parents=True)
    (renpy_lib_only / "lib" / "python27.dll").write_bytes(b"stub")
    renpy_lib_exe = renpy_lib_only / "Game.exe"
    renpy_lib_exe.write_bytes(b"stub")
    assert detect_engine(renpy_lib_exe) == renpy_expected

    renpy_rpyc_only = tmp_path / "renpy_rpyc_only"
    (renpy_rpyc_only / "game").mkdir(parents=True)
    (renpy_rpyc_only / "game" / "script.rpyc").write_bytes(b"RENPY RPC2")
    renpy_rpyc_exe = renpy_rpyc_only / "Game.exe"
    renpy_rpyc_exe.write_bytes(b"stub")
    assert detect_engine(renpy_rpyc_exe) == renpy_expected

    # Library-root stop guard: must NOT climb into `games/` and misclassify from sibling folders.
    games_lib_root = tmp_path / "games_boundary" / "games"
    (games_lib_root / "renpy").mkdir(parents=True)
    isolated_sub = games_lib_root / "lib" / "py3-windows-x86_64"
    isolated_sub.mkdir(parents=True)
    isolated_exe = isolated_sub / "not_renpy.exe"
    isolated_exe.write_bytes(_build_pe_bytes(pe32_plus=True, imports=None))
    assert detect_engine(isolated_exe).engine_id == "unknown_native"

    kirikiri_expected = EngineProfile(
        "kirikiri", "Kirikiri", ("kirikiri.js", "win32_gdi.js", "auto_discover.js"), None
    )
    krkr_dir = tmp_path / "kirikiri_game"
    krkr_dir.mkdir()
    krkr_exe = krkr_dir / "Fate.exe"
    krkr_exe.write_bytes(b"stub")
    (krkr_dir / "data.xp3").write_bytes(b"XP3\r\n \n\x1a\x8b\x67\x01")
    assert detect_engine(krkr_exe) == kirikiri_expected

    krkr_plugin_dir = tmp_path / "kirikiri_plugin_only"
    krkr_plugin_dir.mkdir()
    krkr_plugin_exe = krkr_plugin_dir / "Engine.exe"
    krkr_plugin_exe.write_bytes(b"stub")
    (krkr_plugin_dir / "tp_stub.dll").write_bytes(b"stub")
    assert detect_engine(krkr_plugin_exe) == kirikiri_expected

    artemis_expected = EngineProfile(
        "artemis", "Artemis", ("artemis.js", "win32_gdi.js", "auto_discover.js"), None
    )
    artemis_dir = tmp_path / "artemis_game"
    artemis_dir.mkdir()
    artemis_exe = artemis_dir / "Game.exe"
    artemis_exe.write_bytes(b"stub")
    (artemis_dir / "root.pfs.000").write_bytes(b"pf8")
    assert detect_engine(artemis_exe) == artemis_expected

    rgss_expected = EngineProfile(
        "rgss", "RPG Maker (RGSS)", ("rgss.js", "auto_discover.js"), None
    )
    rgss_archive_dir = tmp_path / "rgss_archive"
    rgss_archive_dir.mkdir()
    rgss_archive_exe = rgss_archive_dir / "Game.exe"
    rgss_archive_exe.write_bytes(b"stub")
    (rgss_archive_dir / "Game.rgss3a").write_bytes(b"RGSSAD\x00\x03")
    assert detect_engine(rgss_archive_exe) == rgss_expected

    rgss_sys_dir = tmp_path / "rgss_system_dll"
    (rgss_sys_dir / "System").mkdir(parents=True)
    (rgss_sys_dir / "System" / "RGSS301.dll").write_bytes(b"stub")
    rgss_sys_exe = rgss_sys_dir / "Game.exe"
    rgss_sys_exe.write_bytes(b"stub")
    assert detect_engine(rgss_sys_exe) == rgss_expected


def test_every_supported_engine_profile_includes_auto_discover_last() -> None:
    supported_profiles = [
        value
        for value in vars(detector_mod).values()
        if isinstance(value, EngineProfile) and value.unsupported_reason is None
    ]
    assert len(supported_profiles) >= 12
    for profile in supported_profiles:
        assert "auto_discover.js" in profile.scripts, f"{profile.engine_id} missing auto_discover.js"
        assert profile.scripts[-1] == "auto_discover.js", (
            f"{profile.engine_id} must run auto_discover.js last: {profile.scripts}"
        )


_STELLA_STEAM_EXE = Path(
    r"D:\SteamLibrary\steamapps\common\Stella of The End\Stella_of_The_End.exe"
)


@pytest.mark.skipif(
    not _STELLA_STEAM_EXE.is_file(),
    reason="Local Stella of The End Steam installation not present",
)
def test_detects_local_stella_of_the_end_steam_install_as_artemis_with_auto_discover() -> None:
    assert detect_engine(_STELLA_STEAM_EXE) == EngineProfile(
        "artemis",
        "Artemis",
        ("artemis.js", "win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )


def test_pe_import_probe_routes_real_win32_binary_to_unknown_gdi_and_empty_stub_to_no_gdi(
    tmp_path: Path,
) -> None:
    expected_gdi = EngineProfile(
        "unknown_gdi",
        "Win32 GDI Fallback",
        ("win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # Real standalone Win32 GUI binary (notepad.exe imports GDI32.dll / USER32.dll directly).
    win_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    notepad_src = win_root / "System32" / "notepad.exe"
    gui_dir = tmp_path / "real_win32_gui"
    gui_dir.mkdir()
    copied_gui_exe = gui_dir / "unknown_vn.exe"
    shutil.copy2(notepad_src, copied_gui_exe)
    assert has_win32_text_or_dynamic_imports(copied_gui_exe) is True
    assert detect_engine(copied_gui_exe) == expected_gdi

    # Real CPython launcher (sys.executable) + companion pythonXY.dll (imports KERNEL32 LoadLibraryW/GetProcAddress).
    py_exe_src = Path(sys.executable)
    py_dll_name = f"python{sys.version_info.major}{sys.version_info.minor}.dll"
    py_dll_src = py_exe_src.with_name(py_dll_name)
    py_dir = tmp_path / "real_python_runtime"
    py_dir.mkdir()
    copied_py_exe = py_dir / "unknown_py_vn.exe"
    copied_py_dll = py_dir / py_dll_name
    shutil.copy2(py_exe_src, copied_py_exe)
    shutil.copy2(py_dll_src, copied_py_dll)
    assert has_win32_text_or_dynamic_imports(copied_py_dll) is True
    assert detect_engine(copied_py_exe) == expected_gdi

    stub_dir = tmp_path / "empty_pe_stub"
    stub_dir.mkdir()
    stub_exe = stub_dir / "headless_native.exe"
    stub_exe.write_bytes(_build_pe_bytes(pe32_plus=True, imports=None))

    assert has_win32_text_or_dynamic_imports(stub_exe) is False
    assert detect_engine(stub_exe) == EngineProfile(
        "unknown_native",
        "Unknown Native",
        ("auto_discover.js",),
        None,
        False,
    )


def test_pe_import_probe_handles_pe32_dynamic_thunks_sibling_dlls_and_malformed_inputs(
    tmp_path: Path,
) -> None:
    pe32_freetype = tmp_path / "pe32_ft.exe"
    pe32_freetype.write_bytes(
        _build_pe_bytes(pe32_plus=False, imports=[("freetype-6.dll", ["FT_Init_FreeType"])])
    )
    assert has_win32_text_or_dynamic_imports(pe32_freetype) is True

    pe32_libfreetype = tmp_path / "pe32_libft.exe"
    pe32_libfreetype.write_bytes(
        _build_pe_bytes(pe32_plus=False, imports=[("libfreetype-6.dll", ["FT_Load_Char"])])
    )
    assert has_win32_text_or_dynamic_imports(pe32_libfreetype) is True

    pe32_sdl_ttf = tmp_path / "pe32_sdl_ttf.exe"
    pe32_sdl_ttf.write_bytes(
        _build_pe_bytes(pe32_plus=False, imports=[("SDL2_ttf.dll", ["TTF_RenderUTF8_Blended"])])
    )
    assert has_win32_text_or_dynamic_imports(pe32_sdl_ttf) is True
    assert detect_engine(pe32_sdl_ttf) == EngineProfile(
        "unknown_gdi",
        "Win32 GDI Fallback",
        ("win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    kernel_no_dyn = tmp_path / "kernel_sleep_only.exe"
    kernel_no_dyn.write_bytes(
        _build_pe_bytes(pe32_plus=True, imports=[("KERNEL32.dll", [1, "Sleep", "ExitProcess"])])
    )
    assert has_win32_text_or_dynamic_imports(kernel_no_dyn) is False

    kernelbase_ft_only = tmp_path / "kernelbase_ft.exe"
    kernelbase_ft_only.write_bytes(
        _build_pe_bytes(
            pe32_plus=True,
            imports=[("KernelBase.dll", [42, "GetProcAddress"])],
            use_original_first_thunk=False,
        )
    )
    assert has_win32_text_or_dynamic_imports(kernelbase_ft_only) is True

    # Sibling DLL fallback when main .exe has no import table
    sibling_dir = tmp_path / "sibling_dll_game"
    sibling_dir.mkdir()
    bare_exe = sibling_dir / "Launcher.exe"
    bare_exe.write_bytes(_build_pe_bytes(pe32_plus=False, imports=None))
    sibling_dll = sibling_dir / "renderer.dll"
    sibling_dll.write_bytes(_build_pe_bytes(pe32_plus=False, imports=[("dwrite.dll", ["DWriteCreateFactory"])]))
    assert detect_engine(bare_exe) == EngineProfile(
        "unknown_gdi",
        "Win32 GDI Fallback",
        ("win32_gdi.js", "auto_discover.js"),
        None,
        False,
    )

    # .bss section with SizeOfRawData == 0 covering Import Directory RVA must not alias into file bytes
    bss_raw = bytearray(_build_pe_bytes(pe32_plus=True, imports=[("GDI32.dll", ["TextOutW"])]))
    sec_off = 0x40 + 24 + 0xF0
    bss_raw[sec_off : sec_off + 8] = b".bss\x00\x00\x00\x00"
    struct.pack_into("<I", bss_raw, sec_off + 16, 0)  # SizeOfRawData = 0
    bss_pe = tmp_path / "bss_import_alias.exe"
    bss_pe.write_bytes(bytes(bss_raw))
    assert has_win32_text_or_dynamic_imports(bss_pe) is False

    # Corrupt, truncated, and missing files must return False cleanly without raising
    corrupt = tmp_path / "corrupt.exe"
    corrupt.write_bytes(b"MZ" + b"\xff" * 80)
    assert has_win32_text_or_dynamic_imports(corrupt) is False
    assert has_win32_text_or_dynamic_imports(tmp_path / "missing.exe") is False
    subprocess.run(
        [sys.executable, "-c", "import sys, core.hook.detector; assert 'frida' not in sys.modules"],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )


def test_find_chromium_renderer_pids_filters_renderer_children_and_excludes_gpu_utility(
    tmp_path: Path,
) -> None:
    real_py_exe = Path(sys.executable).resolve()
    browser_pid = os.getpid()

    # Single-process fallback when no renderer child exists
    assert find_chromium_renderer_pids(browser_pid, real_py_exe) == [browser_pid]

    procs: list[subprocess.Popen[bytes]] = []
    try:
        def _spawn(*extra_flags: str) -> subprocess.Popen[bytes]:
            proc = subprocess.Popen(
                [str(real_py_exe), "-c", "import time; time.sleep(15)", *extra_flags],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            procs.append(proc)
            return proc

        gpu_proc = _spawn("--type=gpu-process")
        util_proc = _spawn("--type=utility", "--utility-sub-type=audio.mojom.AudioService")
        crash_proc = _spawn("--type=crashpad-handler")
        broker_proc = _spawn("--type=broker")
        ext_renderer = _spawn("--type=renderer", "--extension-process")
        main_renderer = _spawn("--type=renderer", "--lang=ja", "--nwapp-path=www")

        resolved = find_chromium_renderer_pids(browser_pid, real_py_exe)
        assert resolved == [main_renderer.pid, ext_renderer.pid]
        assert gpu_proc.pid not in resolved
        assert util_proc.pid not in resolved
        assert crash_proc.pid not in resolved
        assert broker_proc.pid not in resolved

        # Descendants whose image path is outside game_exe.resolve().parent must be ignored
        outside_game_dir = tmp_path / "isolated_nw_game"
        outside_game_dir.mkdir()
        outside_exe = outside_game_dir / "Game.exe"
        outside_exe.write_bytes(b"MZ")
        assert find_chromium_renderer_pids(browser_pid, outside_exe) == [browser_pid]
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    assert "has_pe_cli_header" in detector_mod.__all__
    assert "find_chromium_renderer_pids" in detector_mod.__all__


def test_find_chromium_renderer_pids_handles_grandchild_cycles_and_cmdline_buffer_resize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    game_dir = tmp_path / "NWGame"
    (game_dir / "sub").mkdir(parents=True)
    game_exe = game_dir / "Game.exe"
    game_exe.write_bytes(b"MZ")
    helper_exe = game_dir / "sub" / "nw.exe"
    helper_exe.write_bytes(b"MZ")

    outside_dir = tmp_path / "NWGame_Other"
    outside_dir.mkdir()
    outside_exe = outside_dir / "nw.exe"
    outside_exe.write_bytes(b"MZ")

    # Tree: 100 -> 101 (launcher) -> 102 (grandchild renderer, huge cmdline),
    #       100 -> 103 (extension renderer), 100 -> 104 (outside dir renderer),
    #       plus cycle 200 -> 201 -> 200 and 102 -> 100
    snapshot_rows = [
        (100, 4),
        (101, 100),
        (103, 100),
        (104, 100),
        (102, 101),
        (100, 102),
        (200, 201),
        (201, 200),
    ]
    long_padding = "A" * 1600
    proc_table: dict[int, tuple[str, str]] = {
        101: (str(game_exe.resolve()), f'"{game_exe}" --no-sandbox'),
        102: (str(helper_exe.resolve()), f'"{helper_exe}" --type=renderer --pad={long_padding}'),
        103: (str(game_exe.resolve()), f'"{game_exe}" --type=renderer --extension-process'),
        104: (str(outside_exe.resolve()), f'"{outside_exe}" --type=renderer'),
    }

    open_access_flags: list[int] = []
    closed_handles: list[int] = []
    cursor = {"idx": 0}

    class MockSnapKernel32:
        def CreateToolhelp32Snapshot(self, flags: int, pid: int) -> int:
            assert flags == 0x00000002
            return 0x9000

        def Process32FirstW(self, handle: int, entry_ptr: object) -> int:
            assert handle == 0x9000
            cursor["idx"] = 0
            entry = ctypes.cast(entry_ptr, ctypes.POINTER(detector_mod._PROCESSENTRY32W)).contents
            entry.th32ProcessID, entry.th32ParentProcessID = snapshot_rows[0]
            return 1

        def Process32NextW(self, handle: int, entry_ptr: object) -> int:
            assert handle == 0x9000
            cursor["idx"] += 1
            if cursor["idx"] >= len(snapshot_rows):
                return 0
            entry = ctypes.cast(entry_ptr, ctypes.POINTER(detector_mod._PROCESSENTRY32W)).contents
            entry.th32ProcessID, entry.th32ParentProcessID = snapshot_rows[cursor["idx"]]
            return 1

        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            open_access_flags.append(access)
            assert access == 0x1000
            assert not inherit
            return 0xA000 + pid if pid in proc_table else 0

        def QueryFullProcessImageNameW(
            self, handle: int, flags: int, buf: object, size_ptr: object
        ) -> int:
            pid = handle - 0xA000
            path_str = proc_table[pid][0]
            size_val = ctypes.cast(size_ptr, ctypes.POINTER(wintypes.DWORD))
            wchar_buf = ctypes.cast(buf, ctypes.POINTER(wintypes.WCHAR))
            for i, ch in enumerate(path_str):
                wchar_buf[i] = ch
            wchar_buf[len(path_str)] = "\0"
            size_val[0] = len(path_str)
            return 1

        def CloseHandle(self, handle: int) -> int:
            closed_handles.append(handle)
            return 1

    class MockNtdll:
        def NtQueryInformationProcess(
            self,
            handle: int,
            info_class: int,
            buf: object,
            buf_len: int,
            ret_len_ptr: object,
        ) -> int:
            assert info_class == 60
            pid = handle - 0xA000
            cmd_str = proc_table[pid][1]
            encoded = cmd_str.encode("utf-16-le")
            header_size = ctypes.sizeof(detector_mod._UNICODE_STRING)
            needed = header_size + len(encoded) + 2
            ret_len = ctypes.cast(ret_len_ptr, ctypes.POINTER(wintypes.ULONG))
            ret_len[0] = needed
            if buf_len < needed:
                return ctypes.c_long(0xC0000004).value
            buf_addr = ctypes.addressof(buf)  # type: ignore[arg-type]
            us = detector_mod._UNICODE_STRING.from_address(buf_addr)
            us.Length = len(encoded)
            us.MaximumLength = len(encoded) + 2
            us.Buffer = buf_addr + header_size
            ctypes.memmove(buf_addr + header_size, encoded, len(encoded))
            return 0

    monkeypatch.setattr(detector_mod, "kernel32", MockSnapKernel32())
    monkeypatch.setattr(detector_mod, "ntdll", MockNtdll())

    assert find_chromium_renderer_pids(100, game_exe) == [102, 103]
    assert all(flag == 0x1000 for flag in open_access_flags)
    assert 0x9000 in closed_handles
    for opened_pid in (101, 102, 103, 104):
        assert (0xA000 + opened_pid) in closed_handles
    assert find_chromium_renderer_pids(0, game_exe) == []
    assert find_chromium_renderer_pids(-5, game_exe) == []
