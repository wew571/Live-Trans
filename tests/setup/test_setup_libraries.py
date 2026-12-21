from contextlib import contextmanager
from io import StringIO
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from core.setup.setup_types import DownloadInterrupted


def test_live_transformers_does_not_satisfy_main_transformers(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv("LIVE_PYTHONPATH", raising=False)
    monkeypatch.delenv("MANGALENS_LIVE_PYTHON", raising=False)
    root = _root(tmp_path, "transformers==4.57.1", "transformers==5.23.0")
    _wheel(tmp_path, "transformers", "5.23.0", "transformers")
    _wheel(root / "models" / "live-runtime", "transformers", "5.23.0", "transformers")

    items = _items(setup, root)

    assert not items["main:transformers"].is_ready()
    assert items["live:transformers"].is_ready()


def test_metadata_without_recorded_module_does_not_unlock_startup(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    monkeypatch.syspath_prepend(str(tmp_path))
    _wheel(tmp_path, "transitional-test-wheel", "1.0", "transitional_test_wheel")
    (tmp_path / "transitional_test_wheel" / "__init__.py").unlink()

    root = _root(tmp_path, "transitional-test-wheel==1.0")
    assert not _items(setup, root)["main:transitional-test-wheel"].is_ready()


def test_installer_only_passes_selected_package_to_pip(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    commands = []

    def pip(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="success")

    _mock_pip(monkeypatch, setup, pip)
    root = _root(tmp_path, "sample-missing==3.0\nother-missing==7.0")
    _items(setup, root)["main:sample-missing"].install(lambda *_: None)

    assert len(commands) == 1
    assert commands[0][:9] == [sys.executable, "-E", "-s", "-u", "-X", "utf8", "-m", "pip", "install"]
    assert commands[0][-1] == "sample-missing==3.0"
    assert "other-missing==7.0" not in commands[0]


def test_main_scan_rejects_multiple_opencv_wheels_in_the_same_directory(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    monkeypatch.syspath_prepend(str(tmp_path))
    _wheel(tmp_path, "opencv-contrib-python", "4.10.0.84", "cv2")
    _wheel(tmp_path, "opencv-python", "4.10.0.84", "cv2")
    root = _root(tmp_path, "opencv-contrib-python==4.10.0.84")

    assert not _items(setup, root)["main:opencv-contrib-python"].is_ready()


def test_opencv_reinstalls_the_required_wheel_locally_when_shared_copy_conflicts(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    shared = tmp_path / "shared"
    local = tmp_path / "local"
    local.mkdir()
    _wheel(shared, "opencv-python-headless", "4.13.0.92", "cv2")
    _wheel(shared, "opencv-contrib-python", "4.10.0.84", "cv2")
    monkeypatch.syspath_prepend(str(shared))
    monkeypatch.syspath_prepend(str(local))
    monkeypatch.setattr(setup.sysconfig, "get_path", lambda name: str(local))
    root = _root(tmp_path, "opencv-contrib-python==4.10.0.84")

    def pip(command, **kwargs):
        if "--force-reinstall" in command and "--no-deps" in command:
            _wheel(local, "opencv-contrib-python", "4.10.0.84", "cv2")
        return subprocess.CompletedProcess(command, 0, stdout="success")

    _mock_pip(monkeypatch, setup, pip)
    item = _items(setup, root)["main:opencv-contrib-python"]
    assert not item.is_ready()
    item.install(lambda *_: None)

    assert item.is_ready()
    assert (shared / "opencv_python_headless-4.13.0.92.dist-info").is_dir()


def test_pip_success_without_staged_payload_preserves_previous_live_runtime(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    monkeypatch.delenv("LIVE_PYTHONPATH", raising=False)
    monkeypatch.delenv("MANGALENS_LIVE_PYTHON", raising=False)
    root = _root(tmp_path, "", "transformers==5.23.0")
    runtime = root / "models" / "live-runtime"
    _wheel(runtime, "transformers", "4.57.1", "transformers")

    def pip(command, **kwargs):
        staging = Path(command[command.index("--target") + 1])
        _wheel(staging, "transformers", "5.23.0", "transformers")
        (staging / "transformers" / "__init__.py").unlink()
        return subprocess.CompletedProcess(command, 0, stdout="success")

    _mock_pip(monkeypatch, setup, pip)
    with pytest.raises(RuntimeError, match="transformers"):
        _items(setup, root)["live:transformers"].install(lambda *_: None)

    assert (runtime / "transformers-4.57.1.dist-info").is_dir()
    assert not (runtime / "transformers-5.23.0.dist-info").exists()


def test_live_install_preserves_other_packages_and_replaces_stale_metadata(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    monkeypatch.delenv("LIVE_PYTHONPATH", raising=False)
    monkeypatch.delenv("MANGALENS_LIVE_PYTHON", raising=False)
    root = _root(tmp_path, "", "transformers==5.23.0\ncustom-live-wheel==3.0")
    runtime = root / "models" / "live-runtime"
    _wheel(runtime, "transformers", "4.57.1", "transformers")
    _wheel(runtime, "custom-live-wheel", "3.0", "custom_live_wheel")
    (runtime / "transformers" / "old.py").touch()
    path = runtime / "transformers-4.57.1.dist-info" / "RECORD"
    with path.open("a", encoding="utf-8") as record:
        record.write("transformers/old.py,,\n")

    def pip(command, **kwargs):
        staging = Path(command[command.index("--target") + 1])
        assert command[-1] == "transformers==5.23.0"
        assert "custom-live-wheel==3.0" not in command
        _wheel(staging, "transformers", "5.23.0", "transformers")
        return subprocess.CompletedProcess(command, 0, stdout="success")

    _mock_pip(monkeypatch, setup, pip)
    items = _items(setup, root)
    items["live:transformers"].install(lambda *_: None)

    assert items["live:transformers"].is_ready()
    assert items["live:custom-live-wheel"].is_ready()
    assert not (runtime / "transformers" / "old.py").exists()
    assert not (runtime / "transformers-4.57.1.dist-info").exists()


@pytest.mark.parametrize("persistent", [False, True])
def test_live_runtime_swap_handles_windows_rename_contention(tmp_path, monkeypatch, persistent):
    from core.setup import setup_libraries as setup

    runtime = tmp_path / "live-runtime"
    runtime.mkdir()
    (runtime / "old-wheel").touch()
    staging = tmp_path / "merged"
    staging.mkdir()
    (staging / "new-wheel").touch()
    rename = Path.rename
    attempts = 0

    def rename_with_contention(source, target):
        nonlocal attempts
        if source == staging:
            attempts += 1
            if attempts == 1 or persistent:
                error = PermissionError("Live runtime directory is busy")
                error.winerror = 5
                raise error
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", rename_with_contention)
    monkeypatch.setattr(setup, "sleep", lambda _: None, raising=False)

    if persistent:
        with pytest.raises(PermissionError, match="directory is busy"):
            setup._replace_runtime(runtime, staging)
        assert (runtime / "old-wheel").is_file()
        assert (staging / "new-wheel").is_file()
    else:
        setup._replace_runtime(runtime, staging)
        assert (runtime / "new-wheel").is_file()
        assert not (runtime / "old-wheel").exists()
    assert attempts > 1
    assert not list(tmp_path.glob(".live-runtime-backup-*"))


def test_live_scan_uses_configured_dotenv_overlay(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    monkeypatch.delenv("LIVE_PYTHONPATH", raising=False)
    monkeypatch.delenv("MANGALENS_LIVE_PYTHON", raising=False)
    root = _root(tmp_path, "", "separate-live-wheel==2.0")
    (root / ".env").write_text("LIVE_PYTHONPATH=runtime-override\n", encoding="utf-8")
    _wheel(root / "runtime-override", "separate-live-wheel", "2.0", "separate_live_wheel")

    assert _items(setup, root)["live:separate-live-wheel"].is_ready()
    assert not (root / "models").exists()


def test_live_scan_checks_the_libraries_of_native_only_wheels(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    monkeypatch.delenv("LIVE_PYTHONPATH", raising=False)
    monkeypatch.delenv("MANGALENS_LIVE_PYTHON", raising=False)
    root = _root(tmp_path, "", "nvidia-cublas-cu12==12.9.2.10")
    runtime = root / "models" / "live-runtime"
    library = runtime / "nvidia" / "cublas" / "bin" / "cublas64_12.dll"
    library.parent.mkdir(parents=True)
    library.touch()
    dist = runtime / "nvidia_cublas_cu12-12.9.2.10.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: nvidia-cublas-cu12\nVersion: 12.9.2.10\n", encoding="utf-8")
    (dist / "RECORD").write_text("nvidia/cublas/bin/cublas64_12.dll,,\n", encoding="utf-8")
    item = _items(setup, root)["live:nvidia-cublas-cu12"]

    assert item.is_ready()
    library.unlink()
    assert not item.is_ready()


def test_live_worker_checks_the_alternate_interpreters_packages(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    monkeypatch.delenv("LIVE_PYTHONPATH", raising=False)
    monkeypatch.delenv("MANGALENS_LIVE_PYTHON", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    root = _root(tmp_path, "", "onnxruntime==1.26.0")
    (root / ".env").write_text("MANGALENS_LIVE_PYTHON=worker/python.exe\n", encoding="utf-8")
    external = tmp_path / "external-site-packages"
    _wheel(external, "onnxruntime", "1.26.0", "onnxruntime")

    def inspect(command, **kwargs):
        import json

        assert command[:4] == [str(root / "worker" / "python.exe"), "-E", "-s", "-c"]
        assert str(root / "models" / "live-runtime") in command[-1].split(setup.os.pathsep)
        assert str(root) in command[-1].split(setup.os.pathsep)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps([str(external)]))

    monkeypatch.setattr(setup.subprocess, "run", inspect)
    items = _items(setup, root)

    assert items["live:onnxruntime"].is_ready()


@pytest.mark.parametrize(
    ("message", "error_type"),
    [
        ("ERROR: Could not install packages due to an OSError: HTTPS read timed out", DownloadInterrupted),
        ("ERROR: No matching distribution found for sample-missing==3.0", RuntimeError),
        ("ERROR: [WinError 5] Access is denied", RuntimeError),
    ],
)
def test_pip_failure_keeps_retriable_network_errors_distinct(tmp_path, monkeypatch, message, error_type):
    from core.setup import setup_libraries as setup

    def pip(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, stdout=message)

    _mock_pip(monkeypatch, setup, pip)
    item = _items(setup, _root(tmp_path, "sample-missing==3.0"))["main:sample-missing"]

    with pytest.raises(error_type, match="sample-missing") as failure:
        item.install(lambda *_: None)

    assert type(failure.value) is error_type
    assert message in str(failure.value)


def _mock_pip(monkeypatch, setup, pip):
    @contextmanager
    def popen(command, **kwargs):
        result = pip(command, **kwargs)
        with StringIO(result.stdout) as stdout:
            yield SimpleNamespace(stdout=stdout, wait=lambda: result.returncode)

    monkeypatch.setattr(setup.subprocess, "Popen", popen)


def _root(tmp_path, main, live=""):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "requirements.txt").write_text(main, encoding="utf-8")
    (root / "requirements-live.txt").write_text(live, encoding="utf-8")
    (root / "requirements-nodeps.txt").touch()
    return root


def _items(setup, root):
    return {item.key: item for item in setup.library_items(root)}


def _wheel(directory: Path, name, version, module, requirement=None):
    package = directory / module
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").touch()
    dist = directory / f"{name.replace('-', '_')}-{version}.dist-info"
    dist.mkdir()
    dependencies = f"Requires-Dist: {requirement}\n" if requirement else ""
    (dist / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n{dependencies}", encoding="utf-8")
    (dist / "RECORD").write_text(f"{module}/__init__.py,,\n", encoding="utf-8")


def test_payload_check_filters_wheel_record_before_building_metadata_paths(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    _wheel(tmp_path, "sample", "1.0", "sample")
    package = tmp_path / "sample"
    (package / "native.pyd").write_bytes(b"native")
    record = tmp_path / "sample-1.0.dist-info" / "RECORD"
    with record.open("a", encoding="utf-8") as stream:
        stream.write('"sample/extra,data.dat",,\nsample/native.pyd,,\n')
    distribution = setup._distribution("sample", [str(tmp_path)])
    monkeypatch.setattr(type(distribution), "files", property(lambda self: pytest.fail("parses whole metadata")))
    assert setup._has_payload(distribution)
    (package / "native.pyd").unlink()
    assert not setup._has_payload(distribution)


def test_setup_manifests_exclude_legacy_dependencies_for_old_settings(tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from core.setup.setup_catalog import build_setup_catalog

    root = tmp_path / "repo"
    root.mkdir()
    project = Path(__file__).resolve().parents[2]
    for filename in ("requirements.txt", "requirements-nodeps.txt", "requirements-live.txt"):
        (root / filename).write_bytes((project / filename).read_bytes())
    monkeypatch.setenv("MANGALENS_OCR_ENGINE", "transformers")
    OCRSettings(ja_model="nllb").save(root)
    catalog = build_setup_catalog(root)

    excluded = {"torch", "torchvision", "transformers", "paddleocr", "paddlex", "paddlepaddle"}
    packages = {resource.item.key.split(":", 1)[1] for resource in catalog.resources if resource.section == "libraries"}
    assert packages.isdisjoint(excluded)
    assert {"onnxruntime-directml", "ctranslate2", "nvidia-cublas-cu12"} <= packages
    for items in (catalog.required, catalog.quick_items):
        assert "live:nvidia-cublas-cu12" not in {item.key for item in items}


def test_distributions_snapshot_caches_discovery_across_checks(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    names = ("pkg-alpha", "pkg_beta", "Pkg.Gamma", "pkg-delta", "pkg-epsilon")
    for index, name in enumerate(names, start=1):
        _wheel(tmp_path, name, f"1.{index}", name.replace("-", "_").replace(".", "_").lower())

    discover_calls = []
    original_discover = setup.metadata.Distribution.discover

    def counting_discover(*args, **kwargs):
        discover_calls.append((args, kwargs))
        return original_discover(*args, **kwargs)

    monkeypatch.setattr(setup.metadata.Distribution, "discover", counting_discover)
    search_path = [str(tmp_path)]

    with setup.distributions_snapshot():
        found = [setup._distribution(name, search_path) for name in ("pkg-alpha", "pkg-beta", "pkg-gamma", "pkg-delta", "pkg-epsilon")]
        assert all(dist is not None for dist in found)
        assert len(discover_calls) == 1

    # Snapshot must not leak past context exit.
    assert setup._distribution("pkg-alpha", search_path) is not None
    assert len(discover_calls) == 2


def test_distributions_snapshot_caches_live_paths_across_checks(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    monkeypatch.delenv("LIVE_PYTHONPATH", raising=False)
    monkeypatch.delenv("MANGALENS_LIVE_PYTHON", raising=False)
    root = _root(tmp_path, "", "pkg-one==1.0\npkg-two==2.0\npkg-three==3.0")
    runtime = root / "models" / "live-runtime"
    for name in ("pkg-one", "pkg-two", "pkg-three"):
        _wheel(runtime, name, "1.0" if name == "pkg-one" else ("2.0" if name == "pkg-two" else "3.0"), name.replace("-", "_"))

    env_reads = []
    original_read_env = setup.read_setup_environment

    def counting_read_env(path):
        env_reads.append(path)
        return original_read_env(path)

    monkeypatch.setattr(setup, "read_setup_environment", counting_read_env)
    items = _items(setup, root)

    with setup.distributions_snapshot():
        assert all(items[f"live:{name}"].is_ready() for name in ("pkg-one", "pkg-two", "pkg-three"))
        assert len(env_reads) == 1


def test_distributions_snapshot_indexes_stems_without_reading_metadata(tmp_path, monkeypatch):
    from importlib import metadata
    from core.setup import setup_libraries as setup

    _wheel(tmp_path, "opencv-contrib-python", "4.10.0.84", "cv2")
    for directory_name in (
        "nvidia_cublas_cu12-12.8.4.1.dist-info",
        "legacy_pkg-1.2-py3.12.egg-info",
        "unrelated_pkg-9.9.dist-info",
    ):
        (tmp_path / directory_name).mkdir()
    (tmp_path / "plain_egg.egg-info").touch()

    metadata_reads = []
    original_metadata = metadata.PathDistribution.metadata.fget

    def tracking_metadata(self):
        metadata_reads.append(self._path.name)
        return original_metadata(self)

    monkeypatch.setattr(metadata.PathDistribution, "metadata", property(tracking_metadata))

    with setup.distributions_snapshot():
        assert setup._distribution("opencv-contrib-python", [str(tmp_path)]) is not None
        assert setup._distribution("nvidia-cublas-cu12", [str(tmp_path)]) is not None
        assert setup._distribution("legacy-pkg", [str(tmp_path)]) is not None
        assert setup._distribution("plain-egg", [str(tmp_path)]) is not None
        assert setup._distribution("missing-pkg", [str(tmp_path)]) is None

    assert metadata_reads == []

    # Fallback reads metadata when _path is absent or not .dist-info/.egg-info (e.g. .egg or mock objects).
    egg_dist = SimpleNamespace(_path=tmp_path / "demo.egg" / "EGG-INFO", metadata={"Name": "Egg-Pkg"})
    mock_dist = SimpleNamespace(metadata={"Name": "Mock-Pkg"})
    monkeypatch.setattr(setup.metadata.Distribution, "discover", lambda **_kwargs: iter((egg_dist, mock_dist)))
    with setup.distributions_snapshot():
        assert setup._distribution("egg-pkg", [str(tmp_path)]) is egg_dist
        assert setup._distribution("mock-pkg", [str(tmp_path)]) is mock_dist


def test_distributions_snapshot_nested_preserves_outer_cache_and_multi_path_keys(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    main_dir = tmp_path / "main"
    live_dir = tmp_path / "live"
    main_dir.mkdir()
    live_dir.mkdir()
    _wheel(main_dir, "pkg-main", "1.0", "pkg_main")
    _wheel(live_dir, "pkg-live", "2.0", "pkg_live")

    discover_calls = []
    original_discover = setup.metadata.Distribution.discover

    def counting_discover(*args, **kwargs):
        discover_calls.append(tuple(kwargs.get("path", ())))
        return original_discover(*args, **kwargs)

    monkeypatch.setattr(setup.metadata.Distribution, "discover", counting_discover)
    main_paths = [str(main_dir)]
    live_paths = [str(live_dir), str(main_dir)]

    with setup.distributions_snapshot():
        assert setup._distribution("pkg-main", main_paths) is not None
        assert setup._distribution("pkg-live", live_paths) is not None
        assert len(discover_calls) == 2

        with setup.distributions_snapshot():
            assert setup._distribution("pkg-main", main_paths) is not None
            assert setup._distribution("pkg-live", live_paths) is not None
            assert len(discover_calls) == 2

        # Exiting the inner snapshot must preserve the outer cache.
        assert setup._distribution("pkg-main", main_paths) is not None
        assert setup._distribution("pkg-live", live_paths) is not None
        assert len(discover_calls) == 2


def test_interpreter_paths_isolates_python_and_prepends_overlay(tmp_path, monkeypatch):
    from core.setup import setup_libraries as setup

    root = tmp_path / "repo"
    runtime = root / "models" / "live-runtime"
    poisoned = tmp_path / "poisoned-pythonpath"
    for directory in (root, runtime, poisoned):
        directory.mkdir(parents=True)
    monkeypatch.setenv("PYTHONPATH", str(poisoned))

    pythonpath = setup.os.pathsep.join((str(runtime), str(root)))
    paths = setup._interpreter_paths(sys.executable, root, pythonpath)

    assert paths[:2] == [str(runtime), str(root)]
    assert str(poisoned) not in paths


def test_live_requirements_pins_pywin32_matching_main_requirements():
    from core.setup import setup_libraries as setup

    project = Path(__file__).resolve().parents[2]
    main_pins = {pin.name: pin.version for pin in setup._read_pins(project / "requirements.txt")}
    live_pins = {pin.name: pin.version for pin in setup._read_pins(project / "requirements-live.txt")}

    assert "pywin32" in live_pins
    assert live_pins["pywin32"] == main_pins["pywin32"] == "312"


def test_main_distribution_check_ignores_external_user_site_packages(tmp_path, monkeypatch):
    import site
    from core.setup import setup_libraries as setup

    purelib = tmp_path / "env" / "Lib" / "site-packages"
    user_site = tmp_path / "appdata" / "Python" / "Python312" / "site-packages"
    dist_info = user_site / "pywebview-6.2.1.dist-info"
    purelib.mkdir(parents=True)
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text("Name: pywebview\nVersion: 6.2.1\n", encoding="utf-8")
    (user_site / "webview").mkdir()
    (user_site / "webview" / "__init__.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(setup.sys, "prefix", str(tmp_path / "env"))
    monkeypatch.setattr(setup.sys, "path", [str(purelib), str(user_site)])
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(user_site))

    assert setup._distribution("pywebview") is None
    with setup.distributions_snapshot():
        assert setup._distribution("pywebview") is None
        live_paths = setup._compute_live_paths(tmp_path / "repo", tmp_path / "repo" / "models" / "live-runtime")
        assert str(user_site) not in live_paths


def test_merge_live_wheels_replaces_conflicting_onnxruntime_variant(tmp_path):
    from core.setup import setup_libraries as setup

    runtime = tmp_path / "live-runtime"
    staging = tmp_path / "staging"
    work = tmp_path / "work"
    runtime.mkdir()
    staging.mkdir()
    work.mkdir()

    _wheel(runtime, "onnxruntime", "1.26.0", "onnxruntime")
    stale_only = runtime / "onnxruntime" / "legacy_cpu_only.py"
    stale_only.write_text("LEGACY = True\n", encoding="utf-8")
    rec_path = runtime / "onnxruntime-1.26.0.dist-info" / "RECORD"
    rec_path.write_text(rec_path.read_text(encoding="utf-8") + "onnxruntime/legacy_cpu_only.py,,\n", encoding="utf-8")

    _wheel(staging, "onnxruntime-directml", "1.24.4", "onnxruntime")
    merged = setup._merge_live_wheels(runtime, staging, work)

    assert not (merged / "onnxruntime-1.26.0.dist-info").exists()
    assert not (merged / "onnxruntime" / "legacy_cpu_only.py").exists()
    assert (merged / "onnxruntime_directml-1.24.4.dist-info").is_dir()
    assert setup._pinned(setup._Pin("onnxruntime-directml", "1.24.4"), [str(merged)])
    assert not setup._pinned(setup._Pin("onnxruntime", "1.26.0"), [str(merged)])


