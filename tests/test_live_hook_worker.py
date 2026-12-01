import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from third_party.lunahook import worker


def test_app_contains_both_game_architectures():
    root = Path(__file__).resolve().parent.parent
    directory = worker._asset_directory(root)
    assert directory == root / "third_party" / "lunahook"
    for bits, machine in ((32, 0x014C), (64, 0x8664)):
        helper, hook = worker._game_assets(directory, bits)
        assert worker._image_machine(helper) == worker._image_machine(hook) == machine


def test_missing_bundle_has_local_error(tmp_path):
    with pytest.raises(RuntimeError, match="included with MangaLens"):
        worker._asset_directory(tmp_path)


def test_bundle_inventory_uses_system_crt(tmp_path):
    directory = tmp_path / "third_party" / "lunahook"
    files = (
        directory / "LunaHook/LunaHost64.dll",
        directory / "LunaHook/BakinClrHelper.dll",
        directory / "LunaHook/LunaTmpFontLoader.dll",
        *worker._game_assets(directory, 32),
        *worker._game_assets(directory, 64),
    )
    for file in files:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    assert worker._asset_directory(tmp_path) == directory


def test_app_bundle_does_not_redistribute_microsoft_runtime_dlls():
    directory = Path(__file__).resolve().parents[1] / "third_party" / "lunahook"
    runtime_names = {"msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"}
    assert not runtime_names.intersection(path.name.casefold() for path in directory.rglob("*.dll"))


def test_host_loader_points_to_setup_when_system_crt_is_missing(tmp_path, monkeypatch):
    host = tmp_path / "LunaHost64.dll"
    host.touch()
    monkeypatch.setattr(worker.c, "CDLL", Mock(side_effect=FileNotFoundError("dependent module missing")))
    monkeypatch.setattr(worker, "_missing_system_runtime", lambda: ("vcruntime140_1.dll",), raising=False)

    with pytest.raises(RuntimeError, match="Visual C\\+\\+.*Setup"):
        worker._load_host(host)


@pytest.mark.parametrize("error", [FileNotFoundError("dependent module missing"), OSError("invalid image")])
def test_host_loader_reports_other_load_errors_without_crt_guidance(tmp_path, monkeypatch, error):
    host = tmp_path / "LunaHost64.dll"
    host.touch()
    check_runtime = Mock(return_value=())
    monkeypatch.setattr(worker.c, "CDLL", Mock(side_effect=error))
    monkeypatch.setattr(worker, "_missing_system_runtime", check_runtime, raising=False)

    with pytest.raises(RuntimeError, match=str(error)) as failure:
        worker._load_host(host)
    assert "Setup" not in str(failure.value)
    assert check_runtime.call_count == int(isinstance(error, FileNotFoundError))


def test_bundled_worker_runs_in_isolation(tmp_path):
    script = Path(__file__).resolve().parents[1] / "third_party" / "lunahook" / "worker.py"
    result = subprocess.run(
        [sys.executable, "-I", str(script), str(tmp_path), "0", str(tmp_path / "game.exe")],
        cwd=tmp_path, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["error"] == "The selected game process has changed or exited."
    assert not result.stderr


@pytest.mark.parametrize(("process_machine", "native_machine", "bits"), [
    (0x014C, 0x8664, 32),
    (0, 0x8664, 64),
    (0, 0x014C, 32),
])
def test_target_machine_bits(process_machine, native_machine, bits):
    assert worker._machine_bits(process_machine, native_machine) == bits


def test_unrecognized_target_machine_is_rejected():
    with pytest.raises(RuntimeError, match="architecture"):
        worker._machine_bits(0, 0xAA64)


def test_stream_key_matches_across_game_restarts():
    first = worker._ThreadParam(17, 0x14308253, 0x1430192B, 0x00501A76)
    restarted = worker._ThreadParam(34, 0x15308253, 0x1530192B, 0x00501A76)
    other_stream = worker._ThreadParam(34, 0x15308253, 0x1530192B, 0x00511A76)

    original = worker._stream_event("HQ@0:example.exe", b"Dialogue", first, "ありがとう。")
    again = worker._stream_event("HQ@0:example.exe", b"Dialogue", restarted, "え？")
    other = worker._stream_event("HQ@0:example.exe", b"Dialogue", other_stream, "Menu")

    assert original["stream"] == again["stream"] != other["stream"]
    assert again["pid"] == 34 and again["text"] == "え？" and again["hook"] == "Dialogue"
