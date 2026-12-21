"""Inventory and install the Python dependencies before importing the application."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import csv

from dataclasses import dataclass
from functools import partial
from importlib import metadata
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import sysconfig
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from time import sleep

from core.config import APP_NAME
from core.setup.setup_environment import read_setup_environment
from core.setup.setup_types import DownloadInterrupted, InstallationItem, InstallLog, Progress


_PIN = re.compile(r"([\w.-]+)(\[[\w,-]+\])?==([\w.+-]+)")
_OPENCV = "opencv-contrib-python"
_OTHER_OPENCV = ("opencv-python", "opencv-python-headless", "opencv-contrib-python-headless")
_ONNXRUNTIME_VARIANTS = ("onnxruntime", "onnxruntime-directml", "onnxruntime-gpu", "onnxruntime-openvino")
_CT2_CUDA = "nvidia-cublas-cu12"
_OPTIONAL_MAIN = {"pywebview"}
_NETWORK_FAILURE = re.compile(
    r"(?:time(?:d)? ?out|readtimeout|connecttimeout|connection (?:reset|aborted|refused|broken)|"
    r"remote end closed|incomplete ?read|broken pipe|network is unreachable|"
    r"failed to establish a new connection|getaddrinfo failed|temporary failure in name resolution|"
    r"(?:429|500|502|503|504) (?:client error|server error|error response|too many requests|"
    r"bad gateway|service unavailable|gateway timeout|internal server error))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Pin:
    name: str
    version: str
    extras: str = ""

    @property
    def requirement(self) -> str:
        return f"{self.name}{self.extras}=={self.version}"


_NORMALIZE_NAME = re.compile(r"[-_.]+")


def _normalize_name(name: str) -> str:
    return _NORMALIZE_NAME.sub("-", name).lower()


def _read_pins(path: Path) -> list[_Pin]:
    pins = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        requirement = line.partition("#")[0].strip()
        if not requirement:
            continue
        match = _PIN.fullmatch(requirement)
        if not match:
            raise ValueError(f"Expected a pinned package in {path.name}: {requirement}")
        package, extras, version = match.groups()
        pins.append(_Pin(_normalize_name(package), version, extras or ""))
    return pins


_distributions_snapshot: ContextVar[
    tuple[dict[tuple[str, ...], dict[str, metadata.Distribution]], dict[tuple[Path, Path], list[str]]] | None
] = ContextVar("setup_library_distributions", default=None)


@contextmanager
def distributions_snapshot():
    """Reuse discovered distributions and live paths while collecting one UI status."""
    if _distributions_snapshot.get() is not None:
        yield
        return
    token = _distributions_snapshot.set(({}, {}))
    try:
        yield
    finally:
        _distributions_snapshot.reset(token)


def _distribution_name(dist: metadata.Distribution) -> str | None:
    dist_path = getattr(dist, "_path", None)
    if isinstance(dist_path, Path):
        path_name = os.path.basename(os.fspath(dist_path))
    else:
        path_name = getattr(dist_path, "name", None)
    if isinstance(path_name, str) and path_name.lower().endswith((".dist-info", ".egg-info")):
        stem = path_name.rpartition(".")[0].partition("-")[0]
        if stem:
            return _normalize_name(stem)
    meta = dist.metadata
    raw_name = meta.get("Name") if meta is not None else None
    if not raw_name:
        raw_name = getattr(dist, "name", None)
    return _normalize_name(raw_name) if raw_name else None


def _main_search_paths() -> list[str]:
    try:
        import site
        user_site = site.getusersitepackages()
    except Exception:
        user_site = None
    if not isinstance(user_site, str) or not user_site:
        return list(sys.path)
    prefix_norm = os.path.normcase(os.path.abspath(sys.prefix))
    user_norm = os.path.normcase(os.path.abspath(user_site))
    if user_norm == prefix_norm or user_norm.startswith(prefix_norm + os.sep):
        return list(sys.path)
    return [
        entry for entry in sys.path
        if not (
            isinstance(entry, (str, os.PathLike))
            and entry
            and os.path.normcase(os.path.abspath(entry)) == user_norm
        )
    ]


def _distribution(name: str, paths=None):
    search_paths = _main_search_paths() if paths is None else paths
    snapshot = _distributions_snapshot.get()
    if snapshot is None:
        return next(metadata.Distribution.discover(name=name, path=search_paths), None)
    by_paths, _ = snapshot
    seen: set = set()
    deduped = []
    norm_key = []
    for entry in search_paths:
        normalized = os.path.normcase(entry) if isinstance(entry, (str, os.PathLike)) else entry
        if normalized not in seen:
            seen.add(normalized)
            deduped.append(entry)
            norm_key.append(normalized)
    key = tuple(norm_key)
    by_name = by_paths.get(key)
    if by_name is None:
        by_name = {}
        for dist in metadata.Distribution.discover(path=deduped):
            dist_name = _distribution_name(dist)
            if dist_name:
                by_name.setdefault(dist_name, dist)
        by_paths[key] = by_name
    return by_name.get(_normalize_name(name))


def _has_payload(distribution: metadata.Distribution) -> bool:
    """A stale dist-info directory does not make a partially removed wheel ready."""
    record = distribution.read_text("RECORD") if isinstance(distribution, metadata.PathDistribution) else None
    if record:
        # importlib.metadata.files stats every path, including headers and data
        # that play no part in checking the executable payload.
        init_sources: list[str] = []
        py_sources: list[str] = []
        native_exts: list[str] = []
        dll_exts: list[str] = []
        for line in record.splitlines():
            if not line or (".py" not in line and ".pyd" not in line and ".so" not in line and ".dll" not in line):
                continue
            rel = line.split(",", 1)[0] if '"' not in line else next(csv.reader((line,)), ("",))[0]
            if not rel:
                continue
            base_name = rel.rsplit("/", 1)[-1]
            if base_name == "__init__.py":
                init_sources.append(rel)
            elif base_name.endswith((".pyd", ".so")) and base_name not in (".pyd", ".so"):
                native_exts.append(rel)
            elif base_name.endswith(".py") and base_name != ".py":
                py_sources.append(rel)
            elif base_name.endswith(".dll") and base_name != ".dll":
                dll_exts.append(rel)
        source = init_sources or ([] if native_exts else py_sources)
        extensions = native_exts or ([] if source else dll_exts)
        if not source and not extensions:
            return False
        targets = ([min(source, key=lambda rel: len(PurePosixPath(rel).parts))] if source else []) + extensions
        dist_path = getattr(distribution, "_path", None)
        if isinstance(dist_path, Path):
            base_dir = os.fspath(dist_path.parent)
            return all(os.path.isfile(os.path.join(base_dir, rel)) for rel in targets)
        return all(distribution.locate_file(PurePosixPath(rel)).is_file() for rel in targets)

    records = distribution.files or ()
    source = [record for record in records if record.name == "__init__.py"]
    extensions = [record for record in records if record.suffix in (".pyd", ".so")]
    if not source and not extensions:
        source = [record for record in records if record.suffix == ".py"]
    if not source and not extensions:
        # Native-only wheels such as nvidia-cublas-cu12 contain only libraries.
        extensions = [record for record in records if record.suffix == ".dll"]
    if not source and not extensions:
        return False
    first_sources = sorted(source, key=lambda record: len(record.parts))[:1]
    return all(distribution.locate_file(record).is_file() for record in first_sources + extensions)


def _pinned(pin: _Pin, paths=None) -> bool:
    distribution = _distribution(pin.name, paths)
    if distribution is None or not _matches(pin.version, distribution.version):
        return False
    if pin.name == _OPENCV:
        directory = str(distribution.locate_file(""))
        if any(_distribution(name, [directory]) for name in _OTHER_OPENCV):
            return False
        if not _provides("cv2", distribution, paths):
            return False
    elif pin.name in _ONNXRUNTIME_VARIANTS:
        directory = str(distribution.locate_file(""))
        if any(_distribution(name, [directory]) for name in _ONNXRUNTIME_VARIANTS if name != pin.name):
            return False
        if not _provides("onnxruntime", distribution, paths):
            return False
    return _has_payload(distribution)


def _provides(module, distribution, paths):
    spec = PathFinder.find_spec(module, paths)
    return bool(
        spec and spec.origin and Path(spec.origin).resolve().is_relative_to(distribution.locate_file(module).resolve())
    )


def _matches(expected: str, actual: str | None) -> bool:
    if actual is None:
        return False
    return expected.lower() == (actual if "+" in expected else actual.split("+", 1)[0]).lower()


def _pip(executable, arguments, root, progress: Progress, label, log: InstallLog | None):
    command = [executable, "-E", "-s", "-u", "-X", "utf8", "-m", "pip", "install",
               "--disable-pip-version-check", "--no-input", "--no-color", *arguments]
    progress(0, None)
    lines = []
    try:
        with subprocess.Popen(
            command,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            for line in process.stdout:
                lines.append(line)
                if log is not None:
                    log(line.rstrip("\n"))
            returncode = process.wait()
    except OSError as error:
        raise RuntimeError(f"Could not run pip to install {label}: {error}") from error
    if returncode:
        output = "".join(lines).strip()
        detail = "\n".join(output.splitlines()[-12:]) or f"pip exited with code {returncode}"
        message = f"Could not install {label} using {executable}.\n{detail}"
        if _NETWORK_FAILURE.search(output) and not re.search(r"certificate verify failed|sslcertverificationerror", output, re.I):
            raise DownloadInterrupted(message)
        raise RuntimeError(message)


def opencv_install_conflicts() -> list[str]:
    install_dirs = {sysconfig.get_path("purelib"), sysconfig.get_path("platlib")}
    return [name for name in _OTHER_OPENCV if _distribution(name, install_dirs)]


def site_packages_writable() -> bool:
    purelib = sysconfig.get_path("purelib")
    if not purelib:
        return True
    target = Path(purelib)
    while not target.exists() and target.parent != target:
        target = target.parent
    try:
        with NamedTemporaryFile(dir=target, prefix=".livetrans-write-probe-"):
            return True
    except OSError:
        return False


def _check_opencv_install_directory():
    conflicts = opencv_install_conflicts()
    if conflicts:
        wheels = " ".join([*conflicts, _OPENCV])
        raise RuntimeError(
            "OpenCV wheels share the same cv2 files. Remove the existing variants from this "
            f"Python environment before installing OpenCV:\n{sys.executable} -m pip uninstall {wheels}"
        )


def _install_main(root, label, pin, constraints, no_deps, progress, log=None):
    if _pinned(pin):
        progress(1, 1)
        return
    if pin.name == _OPENCV:
        _check_opencv_install_directory()
        # NumPy is installed and checked by its own pinned Setup item.
        no_deps = True
    with TemporaryDirectory(prefix="mangalens-pip-") as directory:
        constraint_file = Path(directory) / "constraints.txt"
        constraint_file.write_text(
            "\n".join(f"{entry.name}=={entry.version}" for entry in constraints),
            encoding="utf-8",
        )
        arguments = ["--constraint", str(constraint_file)]
        if no_deps:
            arguments.append("--no-deps")
        wheel = _distribution(pin.name)
        if wheel is not None and _matches(pin.version, wheel.version) and (no_deps or not _has_payload(wheel)):
            arguments.append("--force-reinstall")
        _pip(sys.executable, [*arguments, pin.requirement], root, progress, label, log)
    progress(1, 1)


def _live_executable(root, settings):
    executable = settings.get("MANGALENS_LIVE_PYTHON")
    if not executable:
        return sys.executable
    path = Path(executable)
    if not path.is_absolute() and (path.parent != Path(".") or executable.startswith(".")):
        return str((root / path).resolve())
    return executable


def _compute_live_paths(root, runtime):
    settings = read_setup_environment(root)
    executable = _live_executable(root, settings)
    configured_path = settings.get("LIVE_PYTHONPATH")
    overlay = str(runtime) if configured_path is None else configured_path
    if executable == sys.executable:
        return [*(str(root / entry) for entry in overlay.split(os.pathsep) if entry), *_main_search_paths()]
    pythonpath = os.pathsep.join(path for path in (overlay, str(root)) if path)
    return _interpreter_paths(executable, root, pythonpath)


def _live_paths(root, runtime):
    snapshot = _distributions_snapshot.get()
    if snapshot is None:
        return _compute_live_paths(root, runtime)
    _, live_paths = snapshot
    key = (root, runtime)
    if key not in live_paths:
        live_paths[key] = _compute_live_paths(root, runtime)
    return live_paths[key]


def _interpreter_paths(executable, root, pythonpath):
    try:
        result = subprocess.run(
            [
                executable, "-E", "-s", "-c",
                "import json, os, sys; p = [os.path.abspath(e) for e in sys.argv[1].split(os.pathsep) if e]; print(json.dumps(p + sys.path))",
                pythonpath,
            ],
            cwd=root, capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode == 0:
            return json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    return []


def _live_ready(root, runtime, pin):
    return _pinned(pin, _live_paths(root, runtime))


def _install_live(root, runtime, pin, pins, label, progress, log=None):
    if _live_ready(root, runtime, pin):
        progress(1, 1)
        return
    settings = read_setup_environment(root)
    executable = _live_executable(root, settings)
    if settings.get("LIVE_PYTHONPATH") is not None:
        raise RuntimeError(
            f"Install {pin.requirement} in the configured LIVE_PYTHONPATH, "
            f"or clear that setting to let {APP_NAME} manage its default live runtime."
        )
    runtime.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".live-runtime-", dir=runtime.parent) as directory:
        work = Path(directory)
        staging = work / "packages"
        constraints = work / "constraints.txt"
        constraints.write_text("\n".join(f"{entry.name}=={entry.version}" for entry in pins), encoding="utf-8")
        _pip(
            executable, ["--target", str(staging), "--constraint", str(constraints), pin.requirement],
            root, progress, label, log,
        )
        if not _pinned(pin, [str(staging)]):
            raise RuntimeError(f"Incomplete live runtime installation: {pin.requirement}")
        merged = _merge_live_wheels(runtime, staging, work)
        _replace_runtime(runtime, merged)
    progress(1, 1)


def _merge_live_wheels(runtime, staging, work):
    if not runtime.exists():
        return staging
    merged = work / "merged"
    shutil.copytree(runtime, merged)
    installed_wheels = list(merged.glob("*.dist-info"))
    updated_names = {
        wheel.metadata["Name"].lower().replace("_", "-")
        for wheel in metadata.distributions(path=[str(staging)])
    }
    if _OPENCV in updated_names:
        updated_names.update(_OTHER_OPENCV)
    if updated_names & set(_ONNXRUNTIME_VARIANTS):
        updated_names.update(_ONNXRUNTIME_VARIANTS)
    for directory in installed_wheels:
        wheel = metadata.PathDistribution(directory)
        name = wheel.metadata.get("Name")
        if not name or name.lower().replace("_", "-") not in updated_names:
            continue
        for file in wheel.files or ():
            path = wheel.locate_file(file).resolve()
            if path.is_relative_to(merged.resolve()) and path.is_file():
                path.unlink()
        shutil.rmtree(directory)
    shutil.copytree(staging, merged, dirs_exist_ok=True)
    return merged


def _rename_runtime(source, target):
    # Windows can briefly deny a directory rename while another process scans its files.
    for delay in (0.15, 0.3, 0.6, 1.2, 2.4):
        try:
            source.rename(target)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33}:
                raise
            sleep(delay)
    source.rename(target)


def _replace_runtime(runtime, staged):
    if not runtime.exists():
        _rename_runtime(staged, runtime)
        return
    backup = Path(mkdtemp(prefix=".live-runtime-backup-", dir=runtime.parent))
    previous = backup / runtime.name
    try:
        _rename_runtime(runtime, previous)
    except OSError:
        backup.rmdir()
        raise
    try:
        _rename_runtime(staged, runtime)
    except OSError:
        try:
            _rename_runtime(previous, runtime)
        except OSError as error:
            raise RuntimeError(f"Could not restore the live runtime. Its previous files are at {previous}.") from error
        backup.rmdir()
        raise
    shutil.rmtree(backup, ignore_errors=True)


def _library_item(key, label, is_ready, install, *, optional=False):
    return InstallationItem(key, label, "library", is_ready, install, install_with_log=install, optional=optional)


def _main_library_item(root, pin, constraints, no_deps=False):
    label = f"{pin.name} ({APP_NAME})"
    return _library_item(
        f"main:{pin.name}", label, partial(_pinned, pin),
        partial(_install_main, root, label, pin, constraints, no_deps),
        optional=pin.name in _OPTIONAL_MAIN,
    )


def library_items(root: Path) -> list[InstallationItem]:
    """Use the same pin manifests for validation and for pip's resolver."""
    main_pins = _read_pins(root / "requirements.txt")
    no_deps_pins = _read_pins(root / "requirements-nodeps.txt")
    live_pins = _read_pins(root / "requirements-live.txt")
    items = [_main_library_item(root, pin, main_pins) for pin in main_pins]
    items.extend(_main_library_item(root, pin, main_pins, no_deps=True) for pin in no_deps_pins)
    runtime = root / "models" / "live-runtime"
    for pin in live_pins:
        label = f"{pin.name} (Live Translation)"
        items.append(_library_item(
            f"live:{pin.name}", label, partial(_live_ready, root, runtime, pin),
            partial(_install_live, root, runtime, pin, live_pins, label),
            optional=pin.name == _CT2_CUDA,
        ))
    return items
