"""Unit tests for passive anti-cheat, elevation, and architecture pre-flight checks."""

from __future__ import annotations

import ast
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

import core.hook.safety as safety
from core.hook.safety import (
    SafetyBlockError,
    preflight_check,
    scan_anti_cheat_files,
    scan_anti_cheat_processes,
    verify_child_process,
    verify_target_process,
)

MSG_INVALID_PROCESS = "Tiến trình game đã chọn không còn hoạt động hoặc đã thay đổi."
MSG_ELEVATION_REQUIRED = (
    "Game đang chạy quyền Administrator — hãy mở game ở quyền thường hoặc tắt Text Hook để dùng OCR."
)
MSG_UNSUPPORTED_ARCH = "Text Hook chỉ hỗ trợ game Windows kiến trúc x86 và x64."


@pytest.mark.parametrize(
    ("entry_name", "is_dir", "expected"),
    [
        ("EasyAntiCheat", True, "EasyAntiCheat"),
        ("EasyAntiCheat_EOS.exe", False, "EasyAntiCheat"),
        ("EasyAntiCheat.exe", False, "EasyAntiCheat"),
        ("EasyAntiCheat_x64.dll", False, "EasyAntiCheat"),
        ("EasyAntiCheat_x86.dll", False, "EasyAntiCheat"),
        ("BattlEye", True, "BattlEye"),
        ("BEService.exe", False, "BattlEye"),
        ("BEService_x64.exe", False, "BattlEye"),
        ("BEClient_x64.dll", False, "BattlEye"),
        ("BEClient.dll", False, "BattlEye"),
        ("AntiCheatExpert", True, "Tencent ACE"),
        ("SGuard64.exe", False, "Tencent ACE"),
        ("SGuardSvc64.exe", False, "Tencent ACE"),
        ("ACE-BASE.sys", False, "Tencent ACE"),
        ("vgk.sys", False, "Riot Vanguard"),
        ("vgc.exe", False, "Riot Vanguard"),
        ("GameGuard", True, "nProtect GameGuard"),
        ("GameMon.des", False, "nProtect GameGuard"),
        ("GameMon64.des", False, "nProtect GameGuard"),
        ("x3.xem", False, "Xigncode3"),
        ("xnina.xem", False, "Xigncode3"),
        ("HoYoKProtect.sys", False, "HoYoKProtect"),
        ("mhyprot2.sys", False, "HoYoKProtect"),
        ("mhyprot3.sys", False, "HoYoKProtect"),
        ("EAAntiCheat.GameServiceLauncher.exe", False, "EA AntiCheat"),
        ("EAAntiCheat.GameService.exe", False, "EA AntiCheat"),
        ("pbsvc.exe", False, "PunkBuster"),
        ("pbcl.dll", False, "PunkBuster"),
    ],
)
def test_detects_all_anti_cheat_file_and_folder_signatures(
    tmp_path: Path, entry_name: str, is_dir: bool, expected: str
) -> None:
    game_dir = tmp_path / "SampleGame"
    game_dir.mkdir()
    game_exe = game_dir / "game.exe"
    game_exe.write_bytes(b"MZ")

    target = game_dir / entry_name
    if is_dir:
        target.mkdir()
    else:
        target.write_bytes(b"\x00")

    assert scan_anti_cheat_files(game_exe) == expected


def test_detects_anti_cheat_files_in_game_dir_and_binaries_win64_parent(tmp_path: Path) -> None:
    clean_dir = tmp_path / "CleanVN"
    clean_dir.mkdir()
    clean_exe = clean_dir / "vn.exe"
    clean_exe.write_bytes(b"MZ")
    assert scan_anti_cheat_files(clean_exe) is None

    # Direct game dir detection (case-insensitive)
    direct_dir = tmp_path / "StarGame"
    direct_dir.mkdir()
    direct_exe = direct_dir / "StarGame.exe"
    direct_exe.write_bytes(b"MZ")
    (direct_dir / "hoyokprotect.SYS").write_bytes(b"\x00")
    assert scan_anti_cheat_files(direct_exe) == "HoYoKProtect"

    # UE4/UE5 2-level ancestor layout: GameRoot/Binaries/Win64/Shipping.exe with AC in GameRoot
    ue_root = tmp_path / "UnrealGame"
    win64_dir = ue_root / "Binaries" / "Win64"
    win64_dir.mkdir(parents=True)
    ue_exe = win64_dir / "UnrealGame-Win64-Shipping.exe"
    ue_exe.write_bytes(b"MZ")
    (ue_root / "EasyAntiCheat").mkdir()
    assert scan_anti_cheat_files(ue_exe) == "EasyAntiCheat"

    # 3 intermediate binary levels: GameRoot is 3 levels above exe.parent -> out of 2-ancestor budget
    deep_root = tmp_path / "TooDeepRoot"
    deep_dir = deep_root / "System" / "Binaries" / "Win64"
    deep_dir.mkdir(parents=True)
    deep_exe = deep_dir / "DeepGame.exe"
    deep_exe.write_bytes(b"MZ")
    (deep_root / "BattlEye").mkdir()
    assert scan_anti_cheat_files(deep_exe) is None


def test_ancestor_scan_stops_at_library_root_and_ignores_sibling_games(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [sys.executable, "-c", "import sys, core.hook.safety; assert 'frida' not in sys.modules"],
        cwd=repo_root,
        check=True,
    )
    safety_source = Path(safety.__file__).read_text(encoding="utf-8")
    assert "import frida" not in safety_source
    for node in ast.walk(ast.parse(safety_source)):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "frida" for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "frida"

    # Standard Steam layout with sibling AC game
    common_dir = tmp_path / "steamapps" / "common"
    vn_dir = common_dir / "AtriMyDearMoments"
    vn_dir.mkdir(parents=True)
    vn_exe = vn_dir / "ATRI.exe"
    vn_exe.write_bytes(b"MZ")

    sibling_ac = common_dir / "Apex Legends" / "EasyAntiCheat"
    sibling_ac.mkdir(parents=True)
    (sibling_ac / "EasyAntiCheat_EOS.exe").write_bytes(b"\x00")
    (common_dir / "EasyAntiCheat").mkdir()

    assert scan_anti_cheat_files(vn_exe) is None

    # Game exe inside an intermediate-named folder ("Win64" / "Bin") directly under a library stop parent
    for library_name in ("common", "steamapps", "Games", "Program Files", "Program Files (x86)"):
        lib_root = tmp_path / f"lib_{library_name}" / library_name
        bin_game_dir = lib_root / "Win64"
        bin_game_dir.mkdir(parents=True)
        bin_exe = bin_game_dir / "IndieVN.exe"
        bin_exe.write_bytes(b"MZ")
        # Even if library root itself has an AC signature, climbing from Win64 must NOT cross lib_root
        (lib_root / "BEService_x64.exe").write_bytes(b"\x00")
        assert scan_anti_cheat_files(bin_exe) is None

    # Filesystem drive root boundary: Win64 right under drive root must never climb into drive root
    drive_root = Path(tmp_path.anchor)
    drive_bin_exe = drive_root / "Win64" / "DriveRootVN.exe"
    assert safety._collect_candidate_game_dirs(drive_bin_exe) == [drive_root / "Win64"]


def test_process_scanner_blocks_active_ac_services_but_ignores_idle_vgtray(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert scan_anti_cheat_processes(["System", "explorer.exe", "vgtray.exe", "steam.exe"]) is None

    expected_daemons = {
        "EasyAntiCheat.exe": "EasyAntiCheat",
        "easyanticheat_eos.exe": "EasyAntiCheat",
        "BEService.exe": "BattlEye",
        "BEService_x64.exe": "BattlEye",
        "vgc.exe": "Riot Vanguard",
        "SGuard64.exe": "Tencent ACE",
        "SGuardSvc64.exe": "Tencent ACE",
        "GameMon.des": "nProtect GameGuard",
        "GameMon64.des": "nProtect GameGuard",
        "EAAntiCheat.GameService.exe": "EA AntiCheat",
        "EAAntiCheat.GameServiceLauncher.exe": "EA AntiCheat",
    }
    for proc_name, display_name in expected_daemons.items():
        assert scan_anti_cheat_processes(["vgtray.exe", proc_name]) == display_name

    # Exercise live Win32 Toolhelp32 snapshot struct layout against real kernel32
    live_snapshot_names = safety._iter_snapshot_process_names()
    assert any(
        name.casefold() == Path(sys.executable).name.casefold() for name in live_snapshot_names
    )

    # Verify default running_names=None uses CreateToolhelp32Snapshot(0x00000002, 0) + Process32FirstW/NextW
    snapshot_calls: list[tuple[int, int]] = []
    closed_handles: list[int] = []
    fake_entries = ["System", "vgtray.exe", "BEService_x64.exe"]
    cursor = {"idx": 0}

    class FakeKernel32:
        def CreateToolhelp32Snapshot(self, flags: int, pid: int) -> int:
            snapshot_calls.append((flags, pid))
            return 0xABCD

        def Process32FirstW(self, handle: int, entry_ptr: object) -> int:
            assert handle == 0xABCD
            cursor["idx"] = 0
            entry = ctypes.cast(entry_ptr, ctypes.POINTER(safety.PROCESSENTRY32W)).contents
            assert entry.dwSize == ctypes.sizeof(safety.PROCESSENTRY32W)
            entry.szExeFile = fake_entries[0]
            return 1

        def Process32NextW(self, handle: int, entry_ptr: object) -> int:
            assert handle == 0xABCD
            cursor["idx"] += 1
            if cursor["idx"] >= len(fake_entries):
                return 0
            entry = ctypes.cast(entry_ptr, ctypes.POINTER(safety.PROCESSENTRY32W)).contents
            entry.szExeFile = fake_entries[cursor["idx"]]
            return 1

        def CloseHandle(self, handle: int) -> int:
            closed_handles.append(handle)
            return 1

    monkeypatch.setattr(safety, "kernel32", FakeKernel32())
    assert scan_anti_cheat_processes() == "BattlEye"
    assert snapshot_calls == [(0x00000002, 0)]
    assert closed_handles == [0xABCD]


def test_verify_target_process_maps_access_denied_and_elevation_mismatch_to_vietnamese_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe_path = tmp_path / "Game.exe"
    exe_path.write_bytes(b"MZ")

    class UnreachableOpenKernel32:
        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            raise AssertionError(f"OpenProcess must not be called for invalid pid={pid!r}")

    monkeypatch.setattr(safety, "kernel32", UnreachableOpenKernel32())
    for bad_pid in (0, -1, -999, True, False, 0x1_0000_0001, "1234"):
        with pytest.raises(SafetyBlockError) as exc_info:
            verify_target_process(bad_pid, exe_path)  # type: ignore[arg-type]
        assert exc_info.value.reason_code == "invalid_process"
        assert str(exc_info.value) == MSG_INVALID_PROCESS

    # Case 1: OpenProcess fails with WinError 5 (ERROR_ACCESS_DENIED) -> elevation_required
    open_calls: list[tuple[int, bool, int]] = []

    class AccessDeniedKernel32:
        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            open_calls.append((access, bool(inherit), pid))
            ctypes.set_last_error(5)
            return 0

    monkeypatch.setattr(safety, "kernel32", AccessDeniedKernel32())
    with pytest.raises(SafetyBlockError) as exc_info:
        verify_target_process(4242, exe_path)
    assert open_calls == [(0x1000, False, 4242)]
    assert exc_info.value.reason_code == "elevation_required"
    assert str(exc_info.value) == MSG_ELEVATION_REQUIRED

    # Case 2: OpenProcess fails with WinError 87 (PID exited) -> invalid_process
    class ExitedKernel32:
        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            ctypes.set_last_error(87)
            return 0

    monkeypatch.setattr(safety, "kernel32", ExitedKernel32())
    with pytest.raises(SafetyBlockError) as exc_info:
        verify_target_process(4242, exe_path)
    assert exc_info.value.reason_code == "invalid_process"
    assert str(exc_info.value) == MSG_INVALID_PROCESS

    # Case 3: OpenProcess succeeds, OpenProcessToken fails with WinError 5 -> elevation_required
    closed: list[int] = []

    class TokenDeniedKernel32:
        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            assert access == 0x1000
            return 0x1111

        def CloseHandle(self, handle: int) -> int:
            closed.append(handle)
            return 1

    class TokenDeniedAdvapi32:
        def OpenProcessToken(self, proc_handle: int, desired_access: int, token_ptr: object) -> int:
            assert proc_handle == 0x1111
            assert desired_access == 0x0008
            ctypes.set_last_error(5)
            return 0

    monkeypatch.setattr(safety, "kernel32", TokenDeniedKernel32())
    monkeypatch.setattr(safety, "advapi32", TokenDeniedAdvapi32())
    with pytest.raises(SafetyBlockError) as exc_info:
        verify_target_process(4242, exe_path)
    assert exc_info.value.reason_code == "elevation_required"
    assert str(exc_info.value) == MSG_ELEVATION_REQUIRED
    assert closed == [0x1111]

    # Case 4: Target token is elevated (TokenIsElevated != 0) while current Python process is NOT elevated
    closed.clear()

    class ElevatedTargetAdvapi32:
        def OpenProcessToken(self, proc_handle: int, desired_access: int, token_ptr: object) -> int:
            assert proc_handle == 0x1111
            assert desired_access == 0x0008
            out = ctypes.cast(token_ptr, ctypes.POINTER(wintypes.HANDLE))
            out[0] = 0x2222
            return 1

        def GetTokenInformation(
            self,
            token_handle: int,
            info_class: int,
            info_ptr: object,
            info_len: int,
            ret_len_ptr: object,
        ) -> int:
            assert token_handle == 0x2222
            assert info_class == 20
            elev = ctypes.cast(info_ptr, ctypes.POINTER(safety.TOKEN_ELEVATION)).contents
            elev.TokenIsElevated = 1
            ret_len = ctypes.cast(ret_len_ptr, ctypes.POINTER(wintypes.DWORD))
            ret_len[0] = ctypes.sizeof(safety.TOKEN_ELEVATION)
            return 1

    monkeypatch.setattr(safety, "advapi32", ElevatedTargetAdvapi32())
    monkeypatch.setattr(safety, "_is_current_process_elevated", lambda: False)
    with pytest.raises(SafetyBlockError) as exc_info:
        verify_target_process(4242, exe_path)
    assert exc_info.value.reason_code == "elevation_required"
    assert str(exc_info.value) == MSG_ELEVATION_REQUIRED
    assert set(closed) == {0x1111, 0x2222}


def test_verify_target_process_returns_32_or_64_and_rejects_arm64_or_mismatched_exe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # End-to-end check against real live current Python process via real Win32 APIs
    live_bits = verify_target_process(os.getpid(), Path(sys.executable))
    assert live_bits in (32, 64)

    expected_exe = tmp_path / "VNGame.exe"
    expected_exe.write_bytes(b"MZ")
    other_exe = tmp_path / "Different.exe"
    other_exe.write_bytes(b"MZ")

    state = {
        "actual_path": str(expected_exe.resolve()),
        "process_machine": 0x014C,
        "native_machine": 0x8664,
    }

    class MockKernel32:
        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            assert access == 0x1000
            return 0x3333

        def QueryFullProcessImageNameW(
            self, handle: int, flags: int, buf: object, size_ptr: object
        ) -> int:
            assert handle == 0x3333
            assert flags == 0
            path_str = str(state["actual_path"])
            size_val = ctypes.cast(size_ptr, ctypes.POINTER(wintypes.DWORD))
            wchar_buf = ctypes.cast(buf, ctypes.POINTER(wintypes.WCHAR))
            for idx, ch in enumerate(path_str):
                wchar_buf[idx] = ch
            wchar_buf[len(path_str)] = "\0"
            size_val[0] = len(path_str)
            return 1

        def IsWow64Process2(
            self, handle: int, proc_machine_ptr: object, native_machine_ptr: object
        ) -> int:
            assert handle == 0x3333
            pm = ctypes.cast(proc_machine_ptr, ctypes.POINTER(wintypes.USHORT))
            nm = ctypes.cast(native_machine_ptr, ctypes.POINTER(wintypes.USHORT))
            pm[0] = int(state["process_machine"])
            nm[0] = int(state["native_machine"])
            return 1

        def CloseHandle(self, handle: int) -> int:
            return 1

    class NonElevatedAdvapi32:
        def OpenProcessToken(self, proc_handle: int, desired_access: int, token_ptr: object) -> int:
            out = ctypes.cast(token_ptr, ctypes.POINTER(wintypes.HANDLE))
            out[0] = 0x4444
            return 1

        def GetTokenInformation(
            self,
            token_handle: int,
            info_class: int,
            info_ptr: object,
            info_len: int,
            ret_len_ptr: object,
        ) -> int:
            elev = ctypes.cast(info_ptr, ctypes.POINTER(safety.TOKEN_ELEVATION)).contents
            elev.TokenIsElevated = 0
            ret_len = ctypes.cast(ret_len_ptr, ctypes.POINTER(wintypes.DWORD))
            ret_len[0] = ctypes.sizeof(safety.TOKEN_ELEVATION)
            return 1

    monkeypatch.setattr(safety, "kernel32", MockKernel32())
    monkeypatch.setattr(safety, "advapi32", NonElevatedAdvapi32())
    monkeypatch.setattr(safety, "_is_current_process_elevated", lambda: False)

    # WOW64 x86 on x64 Windows: process_machine=0x014C -> 32
    assert verify_target_process(1234, expected_exe) == 32

    # Native x64: process_machine=0, native_machine=0x8664 -> 64
    state["process_machine"] = 0x0000
    state["native_machine"] = 0x8664
    assert verify_target_process(1234, expected_exe) == 64

    # Native ARM64: process_machine=0, native_machine=0xAA64 -> unsupported_arch
    state["process_machine"] = 0x0000
    state["native_machine"] = 0xAA64
    with pytest.raises(SafetyBlockError) as exc_info:
        verify_target_process(1234, expected_exe)
    assert exc_info.value.reason_code == "unsupported_arch"
    assert str(exc_info.value) == MSG_UNSUPPORTED_ARCH

    # Mismatched executable path -> invalid_process
    state["actual_path"] = str(other_exe.resolve())
    state["process_machine"] = 0x0000
    state["native_machine"] = 0x8664
    with pytest.raises(SafetyBlockError) as exc_info:
        verify_target_process(1234, expected_exe)
    assert exc_info.value.reason_code == "invalid_process"
    assert str(exc_info.value) == MSG_INVALID_PROCESS


def test_preflight_check_blocks_before_opening_process_when_ac_file_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    game_dir = tmp_path / "ProtectedGame"
    game_dir.mkdir()
    game_exe = game_dir / "ProtectedGame.exe"
    game_exe.write_bytes(b"MZ")
    (game_dir / "EasyAntiCheat_EOS.exe").write_bytes(b"\x00")

    class MustNotOpenKernel32:
        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            raise AssertionError("OpenProcess must never be called when anti-cheat is detected")

    monkeypatch.setattr(safety, "kernel32", MustNotOpenKernel32())

    with pytest.raises(SafetyBlockError) as exc_info:
        preflight_check(9999, game_exe)
    assert exc_info.value.reason_code == "anti_cheat"
    assert (
        str(exc_info.value)
        == "Phát hiện Anti-Cheat (EasyAntiCheat) — Đã khóa Text Hook để bảo vệ tài khoản. Hãy tắt Text Hook để dùng OCR."
    )

    # Also verify active AC process blocks before OpenProcess when files are clean
    (game_dir / "EasyAntiCheat_EOS.exe").unlink()
    monkeypatch.setattr(safety, "scan_anti_cheat_processes", lambda running_names=None: "Riot Vanguard")

    with pytest.raises(SafetyBlockError) as exc_info:
        preflight_check(9999, game_exe)
    assert exc_info.value.reason_code == "anti_cheat"
    assert (
        str(exc_info.value)
        == "Phát hiện Anti-Cheat (Riot Vanguard) đang chạy — Đã khóa Text Hook để bảo vệ tài khoản. Hãy tắt Text Hook để dùng OCR."
    )

    # When both file and process scans are clean, preflight_check delegates to verify_target_process
    monkeypatch.setattr(safety, "scan_anti_cheat_processes", lambda running_names=None: None)
    monkeypatch.setattr(safety, "verify_target_process", lambda pid, exe: 64)
    assert preflight_check(9999, game_exe) == 64


def test_verify_child_process_allows_same_root_helper_and_blocks_outside_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "verify_child_process" in safety.__all__

    # 1. Live Win32 test on a real spawned child process
    real_py_exe = Path(sys.executable).resolve()
    child = subprocess.Popen(
        [str(real_py_exe), "-c", "import time; time.sleep(15)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        live_bits = verify_child_process(child.pid, real_py_exe.parent)
        assert live_bits in (32, 64)

        unrelated_root = tmp_path / "UnrelatedGameFolder"
        unrelated_root.mkdir()
        with pytest.raises(SafetyBlockError) as exc_info:
            verify_child_process(child.pid, unrelated_root)
        assert exc_info.value.reason_code == "invalid_process"
        assert str(exc_info.value) == MSG_INVALID_PROCESS
    finally:
        child.terminate()
        child.wait(timeout=5)

    # 2. Invalid PIDs fail before OpenProcess
    allowed_root = tmp_path / "NWGame"
    allowed_root.mkdir()

    class UnreachableOpenKernel32:
        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            raise AssertionError(f"OpenProcess must not be called for invalid child_pid={pid!r}")

    monkeypatch.setattr(safety, "kernel32", UnreachableOpenKernel32())
    for bad_pid in (0, -1, -999, True, False, 0x1_0000_0001, "1234"):
        with pytest.raises(SafetyBlockError) as exc_info:
            verify_child_process(bad_pid, allowed_root)  # type: ignore[arg-type]
        assert exc_info.value.reason_code == "invalid_process"
        assert str(exc_info.value) == MSG_INVALID_PROCESS

    # 3. Mock Win32 root boundary, 0x1000 access flag, architecture, and elevation checks
    helper_in_root = allowed_root / "nw.exe"
    helper_in_root.write_bytes(b"MZ")
    helper_in_subdir = allowed_root / "bin" / "renderer_helper.exe"
    helper_in_subdir.parent.mkdir(parents=True)
    helper_in_subdir.write_bytes(b"MZ")

    sibling_prefix_dir = tmp_path / "NWGame_Evil"
    sibling_prefix_dir.mkdir()
    outside_prefix_exe = sibling_prefix_dir / "nw.exe"
    outside_prefix_exe.write_bytes(b"MZ")

    state: dict[str, object] = {
        "actual_path": str(helper_in_root.resolve()),
        "process_machine": 0x0000,
        "native_machine": 0x8664,
        "elevated": 0,
    }
    open_calls: list[tuple[int, bool, int]] = []
    closed_handles: list[int] = []

    class MockChildKernel32:
        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            open_calls.append((access, bool(inherit), pid))
            assert access == 0x1000
            return 0x5555

        def QueryFullProcessImageNameW(
            self, handle: int, flags: int, buf: object, size_ptr: object
        ) -> int:
            assert handle == 0x5555
            assert flags == 0
            path_str = str(state["actual_path"])
            size_val = ctypes.cast(size_ptr, ctypes.POINTER(wintypes.DWORD))
            wchar_buf = ctypes.cast(buf, ctypes.POINTER(wintypes.WCHAR))
            for idx, ch in enumerate(path_str):
                wchar_buf[idx] = ch
            wchar_buf[len(path_str)] = "\0"
            size_val[0] = len(path_str)
            return 1

        def IsWow64Process2(
            self, handle: int, proc_machine_ptr: object, native_machine_ptr: object
        ) -> int:
            assert handle == 0x5555
            pm = ctypes.cast(proc_machine_ptr, ctypes.POINTER(wintypes.USHORT))
            nm = ctypes.cast(native_machine_ptr, ctypes.POINTER(wintypes.USHORT))
            pm[0] = int(state["process_machine"])  # type: ignore[arg-type]
            nm[0] = int(state["native_machine"])  # type: ignore[arg-type]
            return 1

        def CloseHandle(self, handle: int) -> int:
            closed_handles.append(handle)
            return 1

    class MockChildAdvapi32:
        def OpenProcessToken(self, proc_handle: int, desired_access: int, token_ptr: object) -> int:
            assert proc_handle == 0x5555
            assert desired_access == 0x0008
            out = ctypes.cast(token_ptr, ctypes.POINTER(wintypes.HANDLE))
            out[0] = 0x6666
            return 1

        def GetTokenInformation(
            self,
            token_handle: int,
            info_class: int,
            info_ptr: object,
            info_len: int,
            ret_len_ptr: object,
        ) -> int:
            assert token_handle == 0x6666
            assert info_class == 20
            elev = ctypes.cast(info_ptr, ctypes.POINTER(safety.TOKEN_ELEVATION)).contents
            elev.TokenIsElevated = int(state["elevated"])  # type: ignore[arg-type]
            ret_len = ctypes.cast(ret_len_ptr, ctypes.POINTER(wintypes.DWORD))
            ret_len[0] = ctypes.sizeof(safety.TOKEN_ELEVATION)
            return 1

    monkeypatch.setattr(safety, "kernel32", MockChildKernel32())
    monkeypatch.setattr(safety, "advapi32", MockChildAdvapi32())
    monkeypatch.setattr(safety, "_is_current_process_elevated", lambda: False)

    # Same root helper (x64) -> 64
    assert verify_child_process(7777, allowed_root) == 64
    assert open_calls[-1] == (0x1000, False, 7777)

    # Nested subdirectory helper (x86 WOW64) -> 32
    state["actual_path"] = str(helper_in_subdir.resolve())
    state["process_machine"] = 0x014C
    assert verify_child_process(7778, allowed_root) == 32

    # Prefix-collision outside directory (NWGame_Evil vs NWGame) -> blocked!
    state["actual_path"] = str(outside_prefix_exe.resolve())
    with pytest.raises(SafetyBlockError) as exc_info:
        verify_child_process(7779, allowed_root)
    assert exc_info.value.reason_code == "invalid_process"
    assert str(exc_info.value) == MSG_INVALID_PROCESS

    # Elevated child when current process is not elevated -> elevation_required
    state["actual_path"] = str(helper_in_root.resolve())
    state["elevated"] = 1
    with pytest.raises(SafetyBlockError) as exc_info:
        verify_child_process(7780, allowed_root)
    assert exc_info.value.reason_code == "elevation_required"
    assert str(exc_info.value) == MSG_ELEVATION_REQUIRED

    # Unsupported ARM64 child -> unsupported_arch
    state["elevated"] = 0
    state["process_machine"] = 0x0000
    state["native_machine"] = 0xAA64
    with pytest.raises(SafetyBlockError) as exc_info:
        verify_child_process(7781, allowed_root)
    assert exc_info.value.reason_code == "unsupported_arch"
    assert str(exc_info.value) == MSG_UNSUPPORTED_ARCH


def _build_minimal_pe_header(sections: list[tuple[bytes, int, int]]) -> bytes:
    """Build a minimal PE64 header with given (name, virtual_size, raw_size) sections."""
    pe_off = 0x80
    opt_size = 0xF0
    sec_off = pe_off + 24 + opt_size
    buf = bytearray(sec_off + len(sections) * 40 + 64)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", buf, pe_off + 4, 0x8664, len(sections), 0, 0, 0, opt_size, 0x0022)
    struct.pack_into("<H", buf, pe_off + 24, 0x020B)
    for idx, (name, vsize, rsize) in enumerate(sections):
        off = sec_off + idx * 40
        buf[off : off + 8] = name[:8].ljust(8, b"\x00")
        struct.pack_into("<III", buf, off + 8, vsize, 0x1000 * (idx + 1), rsize)
    return bytes(buf)


def test_detects_crackproof_companion_and_avoids_false_positives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Positive: PE with .fptable + non-MZ encrypted `<exe>._` companion -> CrackProof
    d1 = tmp_path / "UmaLike"
    d1.mkdir()
    exe1 = d1 / "umamusume.exe"
    exe1.write_bytes(
        _build_minimal_pe_header([(b".text", 0x78000, 0x1000), (b".fptable", 0x60000, 0x1000)])
    )
    (d1 / "umamusume.exe._").write_bytes(b"\x1b\xba\xa9\xec" + b"\x99" * 64)
    assert scan_anti_cheat_files(exe1) == "CrackProof"

    # preflight_check must block BEFORE OpenProcess
    class MustNotOpenKernel32:
        def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
            raise AssertionError("OpenProcess must never be called when CrackProof is detected")

    monkeypatch.setattr(safety, "kernel32", MustNotOpenKernel32())
    with pytest.raises(SafetyBlockError) as exc_info:
        preflight_check(12345, exe1)
    assert exc_info.value.reason_code == "anti_cheat"
    assert "Anti-Cheat (CrackProof)" in str(exc_info.value)

    # 2. Positive: PE with CrackProof stub .text (vsize >= 4x raw_size) + non-MZ `<exe>._`
    d2 = tmp_path / "StubTextLike"
    d2.mkdir()
    exe2 = d2 / "game.exe"
    exe2.write_bytes(_build_minimal_pe_header([(b".text", 0x40000, 0x1000), (b".rdata", 0x2000, 0x2000)]))
    (d2 / "GAME.EXE._").write_bytes(b"\xde\xad\xbe\xef" + b"\x42" * 64)
    assert scan_anti_cheat_files(exe2) == "CrackProof"

    # 3. Negative: VS2022 PE with .fptable WITHOUT `<exe>._` companion must NOT match
    d3 = tmp_path / "NormalVS2022Launcher"
    d3.mkdir()
    exe3 = d3 / "launcher.exe"
    exe3.write_bytes(
        _build_minimal_pe_header([(b".text", 0x8000, 0x8000), (b".fptable", 0x1000, 0x1000)])
    )
    assert scan_anti_cheat_files(exe3) is None

    # 4. Negative: Plain MZ backup named `<exe>._` next to normal PE must NOT match
    d4 = tmp_path / "PlainBackup"
    d4.mkdir()
    exe4 = d4 / "vn.exe"
    exe4.write_bytes(
        _build_minimal_pe_header([(b".text", 0x8000, 0x8000), (b".fptable", 0x1000, 0x1000)])
    )
    (d4 / "vn.exe._").write_bytes(b"MZ" + b"\x00" * 64)
    assert scan_anti_cheat_files(exe4) is None

    # 5. Negative: Non-PE stub with `<exe>._` must NOT match
    d5 = tmp_path / "NonPe"
    d5.mkdir()
    exe5 = d5 / "stub.exe"
    exe5.write_bytes(b"NOT_A_PE")
    (d5 / "stub.exe._").write_bytes(b"\x11\x22\x33\x44" + b"\x00" * 64)
    assert scan_anti_cheat_files(exe5) is None

    # 6. Optional local real-binary check when D:\Umamusume\umamusume.exe exists
    local_uma = Path(r"D:\Umamusume\umamusume.exe")
    if local_uma.is_file():
        assert scan_anti_cheat_files(local_uma) == "CrackProof"
