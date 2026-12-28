from dataclasses import replace
import json
from hashlib import sha256
from pathlib import Path

import pytest

from core.settings.ocr_settings import PRESETS
from core.translation.qwen_assets import qwen_asset


@pytest.fixture
def project(tmp_path, monkeypatch):
    for name in (
        "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
        "XDG_CACHE_HOME", "LIVE_PYTHONPATH", "MANGALENS_LIVE_PYTHON", "MANGALENS_OCR_ENGINE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "project"
    root.mkdir()
    for name in ("requirements.txt", "requirements-nodeps.txt", "requirements-live.txt"):
        (root / name).touch()
    return root


def _catalog(root):
    from core.setup.setup_catalog import build_setup_catalog

    return build_setup_catalog(root)


def _resources(catalog):
    return {resource.item.key: resource for resource in catalog.resources}


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_quick_inventory_includes_optional_project_libraries_before_only_flash_models(project):
    (project / "requirements.txt").write_text("pywebview==6.2.1\n", encoding="utf-8")
    (project / "requirements-live.txt").write_text("ctranslate2==4.8.5\n", encoding="utf-8")
    PRESETS["Ultra"].save(project)

    catalog = _catalog(project)
    assert [item.key for item in catalog.quick_items] == [
        "main:pywebview", "live:ctranslate2", "translate-ja-en", "live-translate-en-vi",
        "live-ocr-det", "live-ocr-rec", "live-ocr-tiny-det",
    ]
    assert {item.key for item in catalog.required} == {
        "live:ctranslate2", "live-ocr-medium-det", "live-ocr-medium-rec",
        "live-translate-qwen-ud-q5_k_xl", "live-qwen-runtime", "live-ocr-tiny-det",
    }


def test_tiny_detection_is_required_but_tiny_recognition_is_optional(project):
    catalog = _catalog(project)
    resources = _resources(catalog)
    detector = resources["live-ocr-tiny-det"]
    recognizer = resources["live-ocr-tiny-rec"]

    assert detector.group == "Flash · Model cơ bản"
    assert not detector.item.optional
    assert detector.item in catalog.required and detector.item in catalog.quick_items
    assert recognizer.group == "OCR · Model bổ sung"
    assert recognizer.item.optional
    assert recognizer.item not in (*catalog.required, *catalog.quick_items)


def test_existing_flash_setup_requests_only_missing_tiny_detector(project, monkeypatch):
    from core.setup import setup_models

    ready = {"translate-ja-en", "live-translate-en-vi", "live-ocr-det", "live-ocr-rec"}
    monkeypatch.setattr(setup_models, "_ready_path", lambda root, env, model: root if model.key in ready else None)
    monkeypatch.setattr(setup_models, "ct2_checkpoint_ready", lambda root, key: key in ready)
    _catalog(project).mark_initialized()

    catalog = _catalog(project)
    assert not catalog.first_run
    assert [item.key for item in catalog.required if not item.is_ready()] == ["live-ocr-tiny-det"]
    ready.add("live-ocr-tiny-det")
    assert all(item.is_ready() for item in catalog.required)


def test_preset_using_tiny_detection_lists_it_once_in_setup(project):
    replace(PRESETS["High"], det="tiny").save(project)
    catalog = _catalog(project)
    for items in (catalog.required, catalog.quick_items):
        assert sum(item.key == "live-ocr-tiny-det" for item in items) == 1


def test_catalog_lists_all_models_and_separates_optional_system_inventory(project):
    (project / "requirements.txt").write_text("pywebview==6.2.1\n", encoding="utf-8")
    (project / "requirements-live.txt").write_text("onnxruntime==1.26.0\nctranslate2==4.8.5\n", encoding="utf-8")
    resources = _resources(_catalog(project))
    assert set(resource.section for resource in resources.values()) == {"models", "runtimes", "libraries"}
    assert sum(key.startswith("live-translate-qwen") for key in resources) == 28
    assert sum(key.startswith("live-qwen-mmproj") for key in resources) == 4
    qwen_runtimes = {key for key, resource in resources.items()
                     if resource.section == "runtimes" and key.startswith("live-qwen-")}
    assert qwen_runtimes == {
        "live-qwen-runtime", "live-qwen-cuda-runtime",
        "live-qwen-dflash-4b", "live-qwen-eagle3-v1-4b", "live-qwen-eagle3-v2-4b",
        "live-qwen-eagle3-v3-4b",
        "live-qwen-eagle3-v4-4b-live-v1-iq4_xs", "live-qwen-eagle3-v4-4b-live-v1-q4_k_m",
        "live-qwen-eagle3-v4-4b-live-v1-q5_k_m", "live-qwen-eagle3-v4-4b-live-v1-q6_k",
        "live-qwen-eagle3-v4-4b-live-v1-q8_0",
        "live-qwen-eagle3-v5-4b-live-v1-iq4_xs", "live-qwen-eagle3-v5-4b-live-v1-q4_k_m",
    }
    assert resources["live-qwen-runtime"].download_size > 0
    assert resources["live-qwen-cuda-runtime"].download_size > 0
    for accel_key in ("live-qwen-dflash-4b", "live-qwen-eagle3-v1-4b", "live-qwen-eagle3-v2-4b", "live-qwen-eagle3-v3-4b"):
        assert resources[accel_key].section == "runtimes"
        assert resources[accel_key].group == "Tăng tốc Qwen"
        assert resources[accel_key].item.optional is True
        assert resources[accel_key].download_size > 0
    for sing_accel_key in (
        "live-qwen-eagle3-v4-4b-live-v1-iq4_xs", "live-qwen-eagle3-v4-4b-live-v1-q4_k_m",
        "live-qwen-eagle3-v4-4b-live-v1-q5_k_m", "live-qwen-eagle3-v4-4b-live-v1-q6_k",
        "live-qwen-eagle3-v4-4b-live-v1-q8_0",
        "live-qwen-eagle3-v5-4b-live-v1-iq4_xs", "live-qwen-eagle3-v5-4b-live-v1-q4_k_m",
    ):
        assert resources[sing_accel_key].section == "runtimes"
        assert resources[sing_accel_key].group == "Tăng tốc Singularity"
        assert resources[sing_accel_key].item.optional is True
        assert resources[sing_accel_key].download_size > 0
    assert resources["live-translate-qwen-4b-live-v1"].group == "Singularity · Live Medium"
    assert resources["live-translate-qwen-4b-live-v1"].label == "Singularity · Live Medium Q4_K_M"
    assert resources["live-translate-qwen-4b-live-v1"].expected_version == "dad53dba39995a34ca3b863b587a344e460e5ea3"
    assert resources["system:webview2"].installable is False
    assert resources["system:webview2"].section == "libraries"
    assert resources["system:webview2"].group == "Windows"
    assert resources["system:live-python"].installable is False
    assert resources["live:onnxruntime"].group == "Live Trans · Dịch và suy luận"
    assert resources["live:ctranslate2"].group == "Live Trans · Dịch và suy luận"
    assert {resources[key].group for key in (
        "translate-ja-en", "live-translate-en-vi", "live-ocr-det", "live-ocr-rec",
    )} == {"Flash · Model cơ bản"}
    assert resources["live-translate-qwen"].group == resources["live-qwen-mmproj-4b"].group == "Qwen · Ultra"
    groups = dict.fromkeys(resource.group for resource in resources.values() if resource.section == "models")
    assert list(groups)[:3] == ["Flash · Model cơ bản", "OCR · Model bổ sung", "Dịch thuật · NLLB"]


@pytest.mark.parametrize(("version", "ready"), [
    (None, False), ("14.43.34808.00", False), ("14.44.35207.00", True),
    ("14.51.36247.00", True), ("invalid", False),
])
def test_catalog_detects_the_text_hook_runtime_without_requiring_it_for_ocr(project, monkeypatch, version, ready):
    from core.setup import setup_catalog

    monkeypatch.setattr(setup_catalog, "_vc_redist_x64_version", lambda: version)
    catalog = _catalog(project)
    resource = _resources(catalog)["system:vc-redist-x64"]

    assert resource.section == "libraries"
    assert resource.group == "Windows"
    assert resource.item.is_ready() is ready
    assert resource.installed_version() == version
    assert resource.installable is False
    assert resource.source == "https://aka.ms/vc14/vc_redist.x64.exe"
    assert resource.item not in (*catalog.required, *catalog.quick_items)


def test_markerless_ready_flash_is_established_even_with_missing_active_optional_models(project, monkeypatch):
    from core.setup import setup_models

    flash = {"translate-ja-en", "live-translate-en-vi", "live-ocr-det", "live-ocr-rec"}
    monkeypatch.setattr(setup_models, "_ready_path", lambda root, env, model: root if model.key in flash else None)
    monkeypatch.setattr(setup_models, "ct2_checkpoint_ready", lambda root, key: key in flash)
    PRESETS["Ultra"].save(project)

    catalog = _catalog(project)
    assert any(not item.is_ready() for item in catalog.required)
    assert not catalog.first_run


def test_initialized_marker_survives_missing_assets(project):
    catalog = _catalog(project)
    assert catalog.first_run
    catalog.mark_initialized()

    assert not _catalog(project).first_run
    assert any(not item.is_ready() for item in _catalog(project).required)


def test_first_run_stays_active_until_marked_after_install(project, monkeypatch):
    from core.setup import setup_models

    ready_keys = set()
    monkeypatch.setattr(
        setup_models, "_ready_path", lambda root, env, model: root if model.key in ready_keys else None,
    )
    monkeypatch.setattr(setup_models, "ct2_checkpoint_ready", lambda root, key: key in ready_keys)
    catalog = _catalog(project)
    assert catalog.first_run

    ready_keys.update(("translate-ja-en", "live-translate-en-vi", "live-ocr-det", "live-ocr-rec", "live-ocr-tiny-det"))
    assert all(item.is_ready() for item in catalog.quick_items)
    assert catalog.first_run

    catalog.mark_initialized()
    assert not catalog.first_run
    marker = project / "models" / ".setup-initialized"
    initial_modified_at = marker.stat().st_mtime_ns
    catalog.mark_initialized()
    assert marker.stat().st_mtime_ns == initial_modified_at


def test_library_version_reports_mismatched_installed_distribution(project, tmp_path, monkeypatch):
    (project / "requirements.txt").write_text("setup-fixture==2.0\n", encoding="utf-8")
    packages = tmp_path / "packages"
    wheel = packages / "setup_fixture-1.7.dist-info"
    _write(wheel / "METADATA", b"Name: setup-fixture\nVersion: 1.7\n")
    monkeypatch.syspath_prepend(str(packages))

    resource = _resources(_catalog(project))["main:setup-fixture"]
    assert resource.expected_version == "2.0"
    assert resource.installed_version() == "1.7"
    assert resource.path == packages
    assert not resource.item.is_ready()
    assert not resource.removable


def test_qwen_metadata_surfaces_exact_partial_and_allows_local_optional_removal(project):
    resource = _resources(_catalog(project))["live-translate-qwen-2b"]
    asset = qwen_asset("2b", "Q4_K_M")
    partial = resource.path.with_name(f"{resource.path.name}.{asset.checksum}.part")
    other = resource.path.with_suffix(".unrelated")
    _write(resource.path, b"GGUF")
    _write(partial, b"resume bytes")
    _write(other, b"user data")

    assert resource.download_size == 1_312_165_056
    assert resource.partial_size() == 12
    assert resource.source == asset.url
    assert resource.removable
    resource.remove()
    assert not resource.path.exists()
    assert not partial.exists()
    assert other.read_bytes() == b"user data"


def test_remove_rechecks_current_vision_settings_after_catalog_creation(project):
    resources = _resources(_catalog(project))
    model = resources["live-translate-qwen-ud-q5_k_xl"]
    projector = resources["live-qwen-mmproj-4b"]
    for resource in (model, projector):
        _write(resource.path, b"GGUF")
        assert resource.removable

    replace(PRESETS["Ultra"], qwen_vision=True).save(project)

    for resource in (model, projector):
        assert not resource.removable
        with pytest.raises(PermissionError):
            resource.remove()
        assert resource.path.is_file()


def test_linked_model_directory_is_not_removable(project, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (project / "model").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks unavailable: {exc}")
    resource = _resources(_catalog(project))["live-translate-qwen-2b"]
    _write(outside / resource.path.name, b"GGUF")

    assert not resource.removable
    with pytest.raises(PermissionError):
        resource.remove()
    assert (outside / resource.path.name).read_bytes() == b"GGUF"


def test_hf_snapshot_stays_read_only_and_exposes_source_revision(project, tmp_path, monkeypatch):
    from core.setup import setup_models

    key = setup_models.NLLB_CUSTOM_MODEL_KEY
    cache = tmp_path / "hf"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    spec = setup_models._model_specs(project)[key]
    revision = spec.revision
    snapshot = setup_models._cache_repo(cache, spec.source) / "snapshots" / revision
    for name in spec.files.required:
        _write(snapshot / name, b"{}")
    resource = _resources(_catalog(project))[key]

    assert resource.path == snapshot
    assert resource.installed_version() == revision
    assert resource.item.is_ready()
    assert not resource.removable
    with pytest.raises(PermissionError):
        resource.remove()
    assert snapshot.is_dir()


def test_pending_multifile_download_counts_completed_components_without_part_files(project):
    resource = _resources(_catalog(project))["live-ocr-medium-det"]
    _write(resource.path / ".mangalens-setup.pending", b"")
    _write(resource.path / "inference.onnx", b"{}")
    _write(resource.path / "inference.yml", b"inference data")
    _write(resource.path / "user-extras.yml", b"unrelated")

    assert not resource.item.is_ready()
    assert resource.partial_size() == 16


def test_optional_managed_ocr_removal_leaves_unowned_files(project):
    resource = _resources(_catalog(project))["live-ocr-medium-rec"]
    _write(resource.path / "inference.yml", b"{}")
    _write(resource.path / "inference.onnx", b"weights")
    _write(resource.path / f"inference.onnx.{'a' * 40}.part", b"partial")
    _write(resource.path / "user-extras.yml", b"unrelated")

    assert resource.removable
    resource.remove()
    assert [path.name for path in resource.path.iterdir()] == ["user-extras.yml"]


def test_optional_medium_ocr_can_be_removed_while_its_preset_is_selected(project):
    PRESETS["Medium"].save(project)
    catalog = _catalog(project)
    resource = _resources(catalog)["live-ocr-medium-det"]
    assert resource.item.key in {item.key for item in catalog.required}
    for name in ("inference.yml", "inference.onnx"):
        _write(resource.path / name, b"{}")

    assert resource.item.is_ready() and resource.removable
    resource.remove()
    assert not resource.item.is_ready()


@pytest.mark.parametrize("folder", ["models", "model"])
def test_project_cached_nllb_can_be_removed_and_downloaded_again(project, monkeypatch, folder):
    from core.setup import setup_models

    PRESETS["Medium"].save(project)
    key = setup_models.NLLB_CUSTOM_MODEL_KEY
    spec = setup_models._model_specs(project)[key]
    cache = project / folder / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    repo = setup_models._cache_repo(cache, spec.source)
    snapshot = repo / "snapshots" / spec.revision

    def install(*_args):
        for name in spec.files.required:
            _write(snapshot / name, b"{}")

    monkeypatch.setattr(setup_models, "_install", install)
    install()
    _write(snapshot / "user-extras.txt", b"keep")
    resource = _resources(_catalog(project))[key]

    assert resource.item.is_ready() and resource.removable
    resource.remove()
    assert not resource.item.is_ready()
    assert (snapshot / "user-extras.txt").read_bytes() == b"keep"
    resource.item.install(lambda *_args: None)
    assert resource.item.is_ready() and resource.removable


def test_external_nllb_cache_is_protected(project, tmp_path, monkeypatch):
    from core.setup import setup_models

    key = setup_models.NLLB_CUSTOM_MODEL_KEY
    cache = tmp_path / "external-cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    spec = setup_models._model_specs(project)[key]
    snapshot = setup_models._cache_repo(cache, spec.source) / "snapshots" / spec.revision
    for name in spec.files.required:
        _write(snapshot / name, b"{}")
    resource = _resources(_catalog(project))[key]

    assert resource.item.is_ready() and not resource.removable
    with pytest.raises(PermissionError):
        resource.remove()
    assert all((snapshot / name).is_file() for name in spec.files.required)


def test_project_nllb_removal_leaves_hugging_face_blobs_intact(project):
    from core.setup import setup_models

    key = setup_models.NLLB_CUSTOM_MODEL_KEY
    spec = setup_models._model_specs(project)[key]
    repo = setup_models._cache_repo(project / "models" / "hub", spec.source)
    snapshot = repo / "snapshots" / spec.revision
    blob = repo / "blobs" / ("b" * 64)
    _write(blob, b"weights")
    *names, linked = spec.files.required
    for name in names:
        _write(snapshot / name, b"{}")
    weights = snapshot / linked
    try:
        weights.symlink_to(blob)
    except OSError as exc:
        pytest.skip(f"File symlinks unavailable: {exc}")
    resource = _resources(_catalog(project))[key]

    assert resource.item.is_ready() and resource.removable
    resource.remove()
    assert not weights.is_symlink()
    assert not resource.item.is_ready()
    assert blob.read_bytes() == b"weights"


def test_optional_vulkan_removal_uses_installer_manifest_and_protects_active_runtime(project):
    from core.setup.setup_models import _RUNTIME_REQUIRED

    resource = _resources(_catalog(project))["live-qwen-runtime"]
    for name in _RUNTIME_REQUIRED:
        _write(resource.path / name, b"runtime")
    manifest = {name: 7 for name in _RUNTIME_REQUIRED}
    _write(resource.path / "installed.json", json.dumps(manifest).encode("utf-8"))
    _write(resource.path / "unknown.dll", b"user extra")
    PRESETS["Ultra"].save(project)
    assert resource.item.is_ready()
    assert not resource.removable

    PRESETS["Flash"].save(project)
    assert resource.removable
    resource.remove()
    assert not resource.item.is_ready()
    assert [path.name for path in resource.path.iterdir()] == ["unknown.dll"]


def test_manager_reads_checkpoint_tokenizer_once_per_status(project, monkeypatch):
    from core.setup import setup_models
    from frontend.setup.model_manager import _read_status

    spec = setup_models._model_specs(project)[setup_models.NLLB_CUSTOM_MODEL_KEY]
    snapshot = project / "models" / "hub" / ("models--" + spec.source.replace("/", "--")) / "snapshots" / spec.revision
    for name in spec.files.required:
        _write(snapshot / name, b"{}" if name.endswith(".json") else b"onnx")
    reads = []
    load = json.load

    def track(stream):
        if Path(stream.name).name == "tokenizer.json":
            reads.append(stream.name)
        return load(stream)

    monkeypatch.setattr(json, "load", track)
    resource = _resources(_catalog(project))[spec.key]
    assert _read_status(resource).ready
    assert len(reads) == 1
    (snapshot / "tokenizer.json").write_bytes(b"invalid JSON")
    assert not _read_status(resource).ready
    assert len(reads) == 2


def test_default_ocr_uses_pinned_onnx_weights(project, monkeypatch):
    from core.setup.setup_models import _model_specs

    monkeypatch.delenv("MANGALENS_OCR_ENGINE", raising=False)
    spec = _model_specs(project)["live-ocr-det"]
    assert spec.source == "PaddlePaddle/PP-OCRv6_small_det_onnx"
    assert spec.files.required == ("inference.onnx", "inference.yml")
    assert len(spec.revision) == 40


def test_nllb_uses_a_removable_ct2_checkpoint_in_its_own_group(project, monkeypatch):
    from core.setup import setup_models
    from core.translation.live_ct2_assets import CT2_ASSETS, ct2_checkpoint_path, write_bundle_manifest

    key = "translate-ja-en-nllb"
    asset = CT2_ASSETS[key]
    asset = replace(asset, sha256s=(sha256(b"weights").hexdigest(),) * len(asset.files), sizes=(7,) * len(asset.files))
    monkeypatch.setitem(CT2_ASSETS, key, asset)
    bundle = project / "models" / "live-ct2-assets" / asset.name
    for name in asset.files:
        _write(bundle / name, b"weights")
    write_bundle_manifest(bundle, asset)
    item = next(item for item in setup_models.model_items(project, include_optional=True) if item.key == key)
    resource = _resources(_catalog(project))[key]
    assert resource.group == "Dịch thuật · NLLB" and not resource.removable

    item.install(lambda *_: None)
    checkpoint = ct2_checkpoint_path(project, key)
    _write(checkpoint / "user-notes.txt", b"keep")
    assert resource.item.is_ready() and resource.removable
    assert resource.installed_version() == asset.revision
    resource.remove()
    assert not resource.item.is_ready()
    assert [path.name for path in checkpoint.iterdir()] == ["user-notes.txt"]


def test_flash_setup_uses_portable_checkpoint_instead_of_upstream_weights(project, monkeypatch):
    from core.setup import setup_models
    from core.translation.live_ct2_assets import CT2_ASSETS, ct2_checkpoint_path, write_bundle_manifest

    key = "translate-ja-en"
    asset = CT2_ASSETS[key]
    hashes = (sha256(b"checkpoint").hexdigest(),) * len(asset.files)
    asset = replace(asset, sha256s=hashes, sizes=(len(b"checkpoint"),) * len(asset.files))
    monkeypatch.setitem(CT2_ASSETS, key, asset)
    item = next(item for item in setup_models.model_items(project) if item.key == key)
    bundle = project / "models" / "live-ct2-assets" / "mitsua-ja-en"
    for name in CT2_ASSETS[key].files:
        _write(bundle / name, b"checkpoint")
    write_bundle_manifest(bundle, CT2_ASSETS[key])
    assert not item.is_ready()
    item.install(lambda *_: None)
    assert item.is_ready()
    resource = _resources(_catalog(project))[key]
    assert resource.path == ct2_checkpoint_path(project, key)
    assert resource.installed_version() == CT2_ASSETS[key].revision


def test_installer_gates_install_delete_on_existing_live_trans_install():
    installer = Path(__file__).resolve().parents[2] / "installer" / "LiveTrans.iss"
    text = installer.read_text(encoding="utf-8")

    sections: dict[str, list[str]] = {}
    current = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(line)

    install_delete = sections.get("InstallDelete", [])
    assert len(install_delete) == 3
    assert any(r'"{app}\core"' in entry for entry in install_delete)
    assert any(r'"{app}\frontend"' in entry for entry in install_delete)
    assert any(r'"{app}\third_party"' in entry for entry in install_delete)
    for entry in install_delete:
        assert "Check: IsExistingLiveTransInstall" in entry

    code_section = "\n".join(sections.get("Code", []))
    assert "function IsExistingLiveTransInstall: Boolean;" in code_section
    assert r"ExpandConstant('{app}\main.py')" in code_section
    assert r"ExpandConstant('{app}\app-version.txt')" in code_section
    assert r"ExpandConstant('{app}\requirements-live.txt')" in code_section
    assert r"ExpandConstant('{app}\runtime\python\pythonw.exe')" in code_section


def test_ct2_sources_use_browsable_hf_tree_and_preserve_custom_mirrors(project, monkeypatch):
    from core.translation.live_ct2_assets import CT2_ASSETS

    monkeypatch.delenv("MANGALENS_CT2_BUNDLE_URL", raising=False)
    resources = _resources(_catalog(project))
    for key, asset in CT2_ASSETS.items():
        source = resources[key].source
        assert source == f"https://huggingface.co/{asset.bundle_repository}/tree/{asset.bundle_revision}"
        assert "/resolve/" not in source

    monkeypatch.setenv("MANGALENS_CT2_BUNDLE_URL", "https://mirror.example.test/resolve/ct2/")
    mirrored = _resources(_catalog(project))
    for key, asset in CT2_ASSETS.items():
        assert mirrored[key].source == f"https://mirror.example.test/resolve/ct2/{asset.name}"

    from core.setup.setup_catalog import _ct2_browse_url

    sample_asset = next(iter(CT2_ASSETS.values()))
    www_url = f"https://www.huggingface.co/{sample_asset.bundle_repository}/resolve/{sample_asset.bundle_revision}"
    assert _ct2_browse_url(www_url, sample_asset) == (
        f"https://www.huggingface.co/{sample_asset.bundle_repository}/tree/{sample_asset.bundle_revision}"
    )


def test_main_library_description_uses_live_trans_app_name(project):
    (project / "requirements.txt").write_text("pywebview==6.2.1\n", encoding="utf-8")
    resource = _resources(_catalog(project))["main:pywebview"]
    assert "Live Trans" in resource.description
    assert "MangaLens" not in resource.description


def test_english_catalog_localizes_all_groups_labels_and_descriptions(project):
    import re
    from core.setup.setup_catalog import build_setup_catalog

    (project / "requirements.txt").write_text("pywebview==6.2.1\n", encoding="utf-8")
    (project / "requirements-live.txt").write_text(
        "numpy==2.2.6\nonnxruntime==1.26.0\nctranslate2==4.8.5\n", encoding="utf-8"
    )

    vi_catalog = build_setup_catalog(project)
    en_catalog = build_setup_catalog(project, lang="EN")
    assert [r.item.key for r in en_catalog.resources] == [r.item.key for r in vi_catalog.resources]

    en_resources = _resources(en_catalog)
    assert en_resources["live-qwen-runtime"].group == "Qwen Runtimes"
    assert en_resources["live-qwen-cuda-runtime"].group == "Qwen Runtimes"
    assert en_resources["live-qwen-dflash-4b"].group == "Qwen Acceleration"
    assert en_resources["live-qwen-eagle3-v1-4b"].group == "Qwen Acceleration"
    assert en_resources["live-qwen-eagle3-v2-4b"].group == "Qwen Acceleration"
    assert en_resources["live-qwen-eagle3-v3-4b"].group == "Qwen Acceleration"
    assert en_resources["live-qwen-eagle3-v4-4b-live-v1-q4_k_m"].group == "Singularity Acceleration"
    assert en_resources["live-qwen-eagle3-v5-4b-live-v1-q4_k_m"].group == "Singularity Acceleration"
    assert en_resources["live-translate-qwen-4b-live-v1"].group == "Singularity · Live Medium"
    assert "Optional · Next-generation Live EAGLE 3 v2" in en_resources["live-qwen-eagle3-v2-4b"].description
    assert "Optional · Compact Live EAGLE 3 v3" in en_resources["live-qwen-eagle3-v3-4b"].description
    assert "Optional · Quant-aware Live EAGLE 3 v5 (Q4_K_M)" in en_resources["live-qwen-eagle3-v5-4b-live-v1-q4_k_m"].description
    assert en_resources["system:live-python"].group == "Live Trans Environment"
    assert en_resources["system:live-python"].label == "Live Trans Python"
    assert en_resources["live-ocr-tiny-det"].group == "Flash · Base Models"
    assert en_resources["live-ocr-tiny-det"].label == "PP-OCRv6 Tiny · Detection (ONNX)"
    assert en_resources["live-ocr-tiny-rec"].group == "OCR · Additional Models"
    assert en_resources["live-ocr-tiny-rec"].label == "PP-OCRv6 Tiny · Recognition (ONNX)"
    assert en_resources["translate-ja-en"].label == "Japanese → English (Mitsua ElanMT)"
    assert en_resources["live-translate-en-vi"].label == "English → Vietnamese (VinAI Translate v2)"
    assert en_resources["translate-ja-en-nllb"].group == "Translation · NLLB"
    assert en_resources["main:pywebview"].group == "App Python"
    assert en_resources["live:numpy"].group == "Live Trans · OCR & Image Processing"
    assert en_resources["live:onnxruntime"].group == "Live Trans · Translation & Inference"

    vietnamese_diacritics = re.compile(r"[\u00c0-\u024f\u1e00-\u1eff]")
    for resource in en_catalog.resources:
        for text in (resource.group, resource.label, resource.description):
            assert not vietnamese_diacritics.search(text), f"{resource.item.key} still contains non-English text: {text!r}"
