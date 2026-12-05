"""Find and stage updates for installations created by the Windows Setup."""

import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from core.config import APP_VERSION, config_dir

REPOSITORY = "wew571/Live-Trans"
LATEST_RELEASE = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
LAUNCHER_PIDS = "LIVE_TRANS_LAUNCHER_PIDS"
_RELEASE_HOSTS = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}
_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_CHECK_INTERVAL = 24 * 60 * 60
_MAX_INSTALLER_BYTES = 1024 ** 3


class UpdateError(Exception):
    pass


@dataclass(frozen=True)
class StagedUpdate:
    version: str
    path: Path
    sha256: str


def _version(value):
    match = _VERSION.fullmatch(value) if isinstance(value, str) and len(value) <= 24 else None
    return tuple(map(int, match.groups())) if match else None


def _read_text(path):
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""


def installed_version(root):
    if sys.platform != "win32":
        return None
    version = _read_text(root / "app-version.txt")
    return version if _version(version) is not None else None


def display_version(root):
    return installed_version(root) or APP_VERSION


def _directory(root):
    return config_dir(root) / "app-update"


def _legacy_directory(root):
    return root / "models" / "app-update"


def _read_setting(root, name):
    primary = _directory(root) / name
    if primary.is_file():
        return _read_text(primary)
    return _read_text(_legacy_directory(root) / name)


def _write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as handle:
        pending = Path(handle.name)
        try:
            handle.write(value)
            handle.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def automatic_enabled(root):
    return _read_setting(root, "automatic.txt") != "off"


def set_automatic_enabled(root, enabled):
    _write_text(_directory(root) / "automatic.txt", "on" if enabled else "off")


def automatic_check_due(root):
    if not automatic_enabled(root):
        return False
    last = _read_setting(root, "last-check.txt")
    if len(last) > 16 or not last.isascii() or not last.isdecimal():
        return True
    return not 0 <= time.time() - int(last) < _CHECK_INTERVAL


def record_check(root):
    _write_text(_directory(root) / "last-check.txt", str(int(time.time())))


class _ReleaseRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc not in _RELEASE_HOSTS:
            raise UpdateError("Unexpected GitHub download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_url(url):
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        pass
    else:
        context.load_verify_locations(cafile=certifi.where())
    headers = {"User-Agent": "Live-Trans-Updater"}
    if url == LATEST_RELEASE:
        headers["Accept"] = "application/vnd.github+json"
    request = Request(url, headers=headers)
    return build_opener(_ReleaseRedirectHandler(), HTTPSHandler(context=context)).open(request, timeout=20)


def _installer_name(version):
    return f"Live-Trans-Setup-v{version}-win-x64.exe"


def _cached_update_in(folder, current_version):
    try:
        version, digest = _read_text(folder / "ready.txt").split()
    except ValueError:
        return None
    parsed = _version(version)
    current = _version(current_version)
    if parsed is None or current is None or parsed <= current or not _SHA256.fullmatch(digest):
        return None
    path = folder / _installer_name(version)
    return StagedUpdate(version, path, digest) if path.is_file() else None


def cached_update(root, current_version):
    primary = _directory(root)
    if (primary / "ready.txt").is_file():
        return _cached_update_in(primary, current_version)
    return _cached_update_in(_legacy_directory(root), current_version)


def _download_installer(url, path, size, expected_hash):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        pending = Path(output.name)
        try:
            size_read = 0
            digest = hashlib.sha256()
            with _open_url(url) as response:
                while chunk := response.read(1024 * 1024):
                    size_read += len(chunk)
                    if size_read > size:
                        raise UpdateError("Installer is larger than the published size")
                    digest.update(chunk)
                    output.write(chunk)
            if size_read != size or digest.hexdigest() != expected_hash:
                raise UpdateError("Installer size or SHA-256 does not match")
            output.close()
            pending.replace(path)
        finally:
            output.close()
            pending.unlink(missing_ok=True)


def fetch_update(root, current_version):
    current = _version(current_version)
    if current is None:
        raise UpdateError("Unknown installed version")
    folder = _directory(root)
    ready_path = folder / "ready.txt"
    legacy_ready_path = _legacy_directory(root) / "ready.txt"
    try:
        with _open_url(LATEST_RELEASE) as response:
            limit = 1024 * 1024
            raw_release = response.read(limit + 1)
            if len(raw_release) > limit:
                raise UpdateError("GitHub release metadata is too large")
            release = json.loads(raw_release)
    except HTTPError as error:
        if error.code == 404:
            error.close()
            ready_path.unlink(missing_ok=True)
            legacy_ready_path.unlink(missing_ok=True)
            return None
        raise
    if not isinstance(release, dict):
        raise UpdateError("Invalid GitHub release metadata")
    tag = release.get("tag_name")
    version = tag[1:] if isinstance(tag, str) and tag.startswith("v") else ""
    parsed = _version(version)
    if parsed is None or parsed <= current or release.get("draft") or release.get("prerelease"):
        ready_path.unlink(missing_ok=True)
        legacy_ready_path.unlink(missing_ok=True)
        return None

    name = _installer_name(version)
    url = f"https://github.com/{REPOSITORY}/releases/download/{tag}/{name}"
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise UpdateError("Invalid GitHub release assets")
    by_name = {asset["name"]: asset for asset in assets
               if isinstance(asset, dict) and isinstance(asset.get("name"), str)}
    installer = by_name.get(name, {})
    checksum = by_name.get(name + ".sha256", {})
    size = installer.get("size")
    if (installer.get("browser_download_url") != url or checksum.get("browser_download_url") != url + ".sha256"
            or type(size) is not int or not 0 < size <= _MAX_INSTALLER_BYTES):
        raise UpdateError("Release is missing the expected Windows installer or checksum")

    with _open_url(url + ".sha256") as response:
        raw_checksum = response.read(1025)
    if len(raw_checksum) > 1024:
        raise UpdateError("Installer SHA-256 file is too large")
    words = raw_checksum.decode("ascii").split()
    if len(words) != 2 or words[1] != name or not _SHA256.fullmatch(words[0].lower()):
        raise UpdateError("Invalid installer SHA-256 file")
    digest = words[0].lower()
    github_digest = installer.get("digest")
    if github_digest and github_digest != f"sha256:{digest}":
        raise UpdateError("GitHub and the release SHA-256 file disagree")

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if path.is_file() and path.stat().st_size == size:
        with path.open("rb") as previous:
            verified = hashlib.file_digest(previous, "sha256").hexdigest() == digest
    else:
        verified = False
    if not verified:
        _download_installer(url, path, size, digest)
    _write_text(ready_path, f"{version} {digest}")
    return StagedUpdate(version, path, digest)


_INSTALL_COMMAND = r"""
$ErrorActionPreference = 'Stop'
try {
    foreach ($idToWait in $env:LIVE_TRANS_UPDATE_WAIT.Split(',')) {
        $process = Get-Process -Id ([int]$idToWait) -ErrorAction SilentlyContinue
        if ($process -and !$process.WaitForExit(30000)) { throw 'Live Trans did not exit in time.' }
    }
    $setup = $env:LIVE_TRANS_UPDATE_SETUP
    $source = [System.IO.File]::OpenRead($setup)
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        $digest = [System.BitConverter]::ToString($sha256.ComputeHash($source)).Replace('-', '')
    } finally {
        $source.Dispose()
        $sha256.Dispose()
    }
    if ($digest -ne $env:LIVE_TRANS_UPDATE_SHA256) {
        throw 'The installer failed SHA-256 verification.'
    }
    $directoryArgument = '/DIR="' + $env:LIVE_TRANS_UPDATE_DIRECTORY + '"'
    $installer = Start-Process -FilePath $setup -ArgumentList $directoryArgument -PassThru -Wait
    if ($installer.ExitCode -eq 0) { Remove-Item -LiteralPath $setup -ErrorAction SilentlyContinue }
} catch {
    Add-Type -AssemblyName System.Windows.Forms
    [void][System.Windows.Forms.MessageBox]::Show($_.Exception.Message, 'Live Trans Setup')
    exit 1
}
"""


def launch_installer(root, update, *, extra_pids=()):
    """Wait outside Python for the dashboard and its launcher before replacing files."""
    if sys.platform != "win32":
        raise UpdateError("Windows Setup requires Windows")
    parent_ids = os.environ.get(LAUNCHER_PIDS, "").split(",")
    pids = [str(os.getpid()), *(str(pid) for pid in extra_pids),
            *(pid for pid in parent_ids if pid.isascii() and pid.isdecimal())]
    env = os.environ | {
        "LIVE_TRANS_UPDATE_WAIT": ",".join(dict.fromkeys(pids)),
        "LIVE_TRANS_UPDATE_SETUP": str(update.path),
        "LIVE_TRANS_UPDATE_SHA256": update.sha256,
        "LIVE_TRANS_UPDATE_DIRECTORY": str(root),
    }
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    command = base64.b64encode(_INSTALL_COMMAND.encode("utf-16-le")).decode("ascii")
    subprocess.Popen(
        [str(powershell), "-NoProfile", "-NonInteractive", "-EncodedCommand", command],
        cwd=tempfile.gettempdir(), env=env, creationflags=subprocess.CREATE_NO_WINDOW,
    )
