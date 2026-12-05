import hashlib
import io
import json

import pytest

from core import app_update


def fake_release(monkeypatch, *, tag="v0.1.10", payload=b"setup", digest=None, prerelease=False):
    name = f"Live-Trans-Setup-{tag}-win-x64.exe"
    download = f"https://github.com/wew571/Live-Trans/releases/download/{tag}/{name}"
    metadata = {
        "tag_name": tag, "draft": False, "prerelease": prerelease,
        "assets": [{"name": name, "size": len(payload), "browser_download_url": download},
                   {"name": name + ".sha256", "browser_download_url": download + ".sha256"}],
    }
    files = {
        app_update.LATEST_RELEASE: json.dumps(metadata).encode(),
        download: payload,
        download + ".sha256": f"{digest or hashlib.sha256(payload).hexdigest()}  {name}\n".encode(),
    }
    calls = []

    def open_url(url):
        calls.append(url)
        return io.BytesIO(files[url])

    monkeypatch.setattr(app_update, "_open_url", open_url)
    return calls


def test_newer_numeric_tag_downloads_and_reuses_verified_installer(tmp_path, monkeypatch):
    calls = fake_release(monkeypatch)
    update = app_update.fetch_update(tmp_path, "0.1.9")
    assert update.version == "0.1.10"
    assert update.path.read_bytes() == b"setup"
    assert app_update.fetch_update(tmp_path, "0.1.9") == update
    assert sum(url.endswith(".exe") for url in calls) == 1


@pytest.mark.parametrize("tag,prerelease", [("v0.1.9", False), ("v0.1.8", False), ("v0.2.0", True)])
def test_current_older_and_prerelease_are_not_downloaded(tmp_path, monkeypatch, tag, prerelease):
    calls = fake_release(monkeypatch, tag=tag, prerelease=prerelease)
    assert app_update.fetch_update(tmp_path, "0.1.9") is None
    assert calls == [app_update.LATEST_RELEASE]


def test_bad_checksum_leaves_no_ready_installer(tmp_path, monkeypatch):
    fake_release(monkeypatch, digest="0" * 64)
    with pytest.raises(app_update.UpdateError, match="SHA-256"):
        app_update.fetch_update(tmp_path, "0.1.9")
    assert app_update.cached_update(tmp_path, "0.1.9") is None
    assert not list(tmp_path.rglob("*.exe"))


def test_release_no_longer_available_clears_cached_install_offer(tmp_path, monkeypatch):
    fake_release(monkeypatch)
    assert app_update.fetch_update(tmp_path, "0.1.9")
    fake_release(monkeypatch, tag="v0.1.9")
    assert app_update.fetch_update(tmp_path, "0.1.9") is None
    assert app_update.cached_update(tmp_path, "0.1.9") is None


def test_automatic_check_defaults_on_and_persists_opt_out(tmp_path, monkeypatch):
    monkeypatch.setattr(app_update.time, "time", lambda: 100_000)
    assert app_update.automatic_enabled(tmp_path)
    assert app_update.automatic_check_due(tmp_path)
    app_update.record_check(tmp_path)
    assert not app_update.automatic_check_due(tmp_path)
    monkeypatch.setattr(app_update.time, "time", lambda: 200_000)
    assert app_update.automatic_check_due(tmp_path)
    app_update.set_automatic_enabled(tmp_path, False)
    assert not app_update.automatic_check_due(tmp_path)
    assert not app_update.automatic_enabled(tmp_path)


def test_ui_waits_for_install_click_even_after_a_manual_check(tmp_path, monkeypatch):
    from frontend import app_update as update_ui

    monkeypatch.setattr(app_update, "installed_version", lambda _: "0.1.9")
    fake_release(monkeypatch)
    callbacks = []
    installs = []

    class ImmediateWorker:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(update_ui, "Thread", ImmediateWorker)
    ui = update_ui.AppUpdates(tmp_path, callbacks.append, lambda: None, installs.append)
    assert ui.action("status", "VI")["enabled"]
    assert not ui.action("off", "VI")["enabled"]
    ui.check_automatically()
    assert not callbacks

    assert ui.action("check", "VI")["busy"]
    callbacks.pop()()
    assert ui.action("status", "VI")["ready"]
    assert not installs
    ui.action("install", "VI")
    assert installs == [ui.update]


def test_display_version_prefers_installed_file_and_falls_back_to_app_version(tmp_path):
    from core.config import APP_VERSION

    assert app_update.installed_version(tmp_path) is None
    assert app_update.display_version(tmp_path) == APP_VERSION

    (tmp_path / "app-version.txt").write_text("not-a-version", encoding="ascii")
    assert app_update.installed_version(tmp_path) is None
    assert app_update.display_version(tmp_path) == APP_VERSION

    (tmp_path / "app-version.txt").write_text("0.1.9\n", encoding="ascii")
    assert app_update.installed_version(tmp_path) == "0.1.9"
    assert app_update.display_version(tmp_path) == "0.1.9"


def test_installed_launcher_propagates_ancestor_pids(tmp_path, monkeypatch):
    import main

    (tmp_path / "app-version.txt").write_text("0.1.4", encoding="ascii")
    monkeypatch.setenv(app_update.LAUNCHER_PIDS, "1234")
    monkeypatch.setattr(main.os, "getpid", lambda: 5678)
    calls = []
    monkeypatch.setattr(main.subprocess, "call", lambda command, **kwargs: calls.append((command, kwargs)) or 0)
    assert main._run_child(["python", "main.py"], tmp_path) == 0
    command, options = calls[0]
    assert command == ["python", "main.py"]
    assert options["cwd"] == tmp_path
    assert options["env"][app_update.LAUNCHER_PIDS] == "1234,5678"
