"""Inventory and metadata for MangaLens Setup Manager."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache, cached_property, partial
import json
from pathlib import Path
import re
import shutil
import stat
import sys
import sysconfig
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from core.config import APP_NAME
from core.setup import setup_libraries as libraries
from core.setup import setup_models as models
from core.translation.live_ct2_assets import (
    CT2_ASSETS, ct2_bundle_url, ct2_checkpoint_files, ct2_checkpoint_path, ct2_download_size, ct2_downloaded_bytes,
)
from core.settings.ocr_settings import (
    FLOW_DIRECT, OCRSettings, OCR_SIZES, PRESETS, QWEN_4B_LIVE_V1, TEXT_HOOK_DET_SIZE, ocr_model_key,
)
from core.translation.qwen_assets import (
    QwenAsset, qwen_asset, qwen_dflash_asset, qwen_dflash_variants,
    qwen_eagle3_v1_asset, qwen_eagle3_v1_variants,
    qwen_eagle3_v2_asset, qwen_eagle3_v2_variants,
    qwen_eagle3_v3_asset, qwen_eagle3_v3_variants,
    qwen_eagle3_v4_asset, qwen_eagle3_v4_quants, qwen_eagle3_v4_variants,
    qwen_eagle3_v5_asset, qwen_eagle3_v5_quants, qwen_eagle3_v5_variants,
    qwen_projector, qwen_projector_variants,
)
from core.setup.setup_environment import read_setup_environment
from core.setup.setup_types import InstallationItem


_PART_FILE = re.compile(r"([\w.-]+)\.(?:[a-f0-9]{40}|[a-f0-9]{64})\.part", re.ASCII)
_TRANSLATION_LABELS = {
    "translate-ja-en": "Nhật → Anh (Mitsua ElanMT)",
    "translate-ja-en-nllb": "Nhật → Anh (NLLB-200 Distilled 600M)",
    "live-translate-en-vi": "Anh → Việt (VinAI Translate v2)",
    models.NLLB_CUSTOM_MODEL_KEY: "Nhật → Việt (NLLB Custom ONNX)",
}
_TRANSLATION_LABELS_EN = {
    "translate-ja-en": "Japanese → English (Mitsua ElanMT)",
    "translate-ja-en-nllb": "Japanese → English (NLLB-200 Distilled 600M)",
    "live-translate-en-vi": "English → Vietnamese (VinAI Translate v2)",
    models.NLLB_CUSTOM_MODEL_KEY: "Japanese → Vietnamese (NLLB Custom ONNX)",
}
_OCR_LABELS = {
    ocr_model_key(role, size): f"PP-OCRv6 {size.title()} · {label}"
    for size in OCR_SIZES
    for role, label in (("det", "Phát hiện"), ("rec", "Nhận dạng"))
}
_OCR_LABELS_EN = {
    ocr_model_key(role, size): f"PP-OCRv6 {size.title()} · {label}"
    for size in OCR_SIZES
    for role, label in (("det", "Detection"), ("rec", "Recognition"))
}
_FLASH_KEYS = {"translate-ja-en", "live-translate-en-vi", "live-ocr-det", "live-ocr-rec"}
_TEXT_HOOK_DET_KEY = ocr_model_key("det", TEXT_HOOK_DET_SIZE)
_FLASH_GROUP = "Flash · Model cơ bản"
_FLASH_GROUP_EN = "Flash · Base Models"
_OCR_GROUP = "OCR · Model bổ sung"
_OCR_GROUP_EN = "OCR · Additional Models"
_NLLB_GROUP = "Dịch thuật · NLLB"
_NLLB_GROUP_EN = "Translation · NLLB"
_QWEN_GROUPS = {
    preset.qwen_model: (
        "Singularity · Live Medium" if preset.qwen_model == QWEN_4B_LIVE_V1 else f"Qwen · {name}"
    )
    for name, preset in PRESETS.items() if preset.flow == FLOW_DIRECT
}
_QWEN_RUNTIME_GROUP = "Bộ chạy Qwen"
_QWEN_RUNTIME_GROUP_EN = "Qwen Runtimes"
_QWEN_ACCEL_GROUP = "Tăng tốc Qwen"
_QWEN_ACCEL_GROUP_EN = "Qwen Acceleration"
_SINGULARITY_ACCEL_GROUP = "Tăng tốc Singularity"
_SINGULARITY_ACCEL_GROUP_EN = "Singularity Acceleration"
_MODEL_GROUP_ORDER = {
    group: rank for rank, group in enumerate((
        _FLASH_GROUP, _OCR_GROUP, _NLLB_GROUP, *_QWEN_GROUPS.values(),
        _QWEN_RUNTIME_GROUP, _QWEN_ACCEL_GROUP, _SINGULARITY_ACCEL_GROUP,
    ))
}
_LIVE_OCR_PACKAGES = {"numpy", "opencv-contrib-python", "pyyaml", "pyclipper"}
VC_REDIST_X64_KEY = "system:vc-redist-x64"
_VC_REDIST_X64_MINIMUM = (14, 44, 35207)
_VC_REDIST_X64_URL = "https://aka.ms/vc14/vc_redist.x64.exe"


@dataclass(frozen=True)
class SetupResource:
    item: InstallationItem
    section: Literal["models", "runtimes", "libraries"]
    group: str
    label: str
    description: str
    expected_version: str | None = None
    download_size: int | None = None
    source: str | None = None
    installable: bool = True
    group_vi: str = ""
    group_en: str = ""
    label_vi: str = ""
    label_en: str = ""
    description_vi: str = ""
    description_en: str = ""
    _english: bool = field(default=False, repr=False)
    _location: Path | Callable[[], Path | None] | None = field(default=None, repr=False)
    _version: Callable[[], str | None] | None = field(default=None, repr=False)
    _partial: Callable[[], int | None] | None = field(default=None, repr=False)
    _local_files: Callable[[], tuple[Path, ...]] | None = field(default=None, repr=False)

    @property
    def path(self) -> Path | None:
        try:
            return self._location() if callable(self._location) else self._location
        except (OSError, ValueError):
            return None

    @property
    def removable(self) -> bool:
        return self._local_files is not None and bool(self._local_files())

    def installed_version(self) -> str | None:
        try:
            return self._version() if self._version is not None else None
        except (OSError, ValueError):
            return None

    def partial_size(self) -> int | None:
        """Return resumable bytes present on disk, when known."""
        try:
            return self._partial() if self._partial is not None else None
        except (OSError, ValueError):
            return None

    def remove(self, *, english: bool | None = None) -> None:
        use_en = self._english if english is None else english
        files = self._local_files() if self._local_files is not None else ()
        if not files:
            raise PermissionError(
                "This resource cannot be removed in Model Manager."
                if use_en else "Tài nguyên này không thể gỡ trong Setup Manager."
            )
        for path in files:
            path.unlink(missing_ok=True)


def _localized_resource(
    item: InstallationItem,
    section: Literal["models", "runtimes", "libraries"],
    group_pair: tuple[str, str],
    label_pair: tuple[str, str],
    description_pair: tuple[str, str],
    *,
    english: bool,
    **kwargs,
) -> SetupResource:
    group_vi, group_en = group_pair
    label_vi, label_en = label_pair
    description_vi, description_en = description_pair
    return SetupResource(
        item,
        section,
        group_en if english else group_vi,
        label_en if english else label_vi,
        description_en if english else description_vi,
        group_vi=group_vi,
        group_en=group_en,
        label_vi=label_vi,
        label_en=label_en,
        description_vi=description_vi,
        description_en=description_en,
        _english=english,
        **kwargs,
    )


@dataclass(frozen=True)
class SetupCatalog:
    resources: tuple[SetupResource, ...]
    required: tuple[InstallationItem, ...]
    quick_items: tuple[InstallationItem, ...]
    _marker: Path = field(repr=False)
    _required_libraries: tuple[InstallationItem, ...] = field(repr=False)
    _active_models: tuple[InstallationItem, ...] = field(repr=False)
    _flash_models: tuple[InstallationItem, ...] = field(repr=False)

    @property
    def first_run(self) -> bool:
        try:
            if self._marker.is_file():
                return False
        except OSError:
            pass
        return self._needs_initialization

    @cached_property
    def _needs_initialization(self) -> bool:
        # Evaluate legacy migration once, before this catalog starts installing resources.
        if not all(map(_ready, self._required_libraries)):
            return True
        if all(map(_ready, self._active_models)):
            return False
        if tuple(item.key for item in self._active_models) == tuple(item.key for item in self._flash_models):
            return True
        return not all(map(_ready, self._flash_models))

    def mark_initialized(self) -> None:
        self._marker.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._marker.touch(exist_ok=False)
        except FileExistsError:
            if not self._marker.is_file():
                raise


def _ready(item: InstallationItem) -> bool:
    try:
        return item.is_ready()
    except Exception:
        return False


def _recorded_version(item: InstallationItem, version: str) -> str | None:
    return version if _ready(item) else None


def _partial_bytes(paths) -> int | None:
    total = 0
    for path in paths:
        try:
            info = path.stat()
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
        except OSError:
            continue
    return total or None


def _removable_files(root: Path, key: str, paths, *, protect_selection=True, blobs: Path | None = None) -> tuple[Path, ...]:
    try:
        if key in _FLASH_KEYS:
            return ()
        files = []
        for path in paths:
            if not path.is_relative_to(root) or path.parent.resolve() != path.parent:
                return ()
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            attributes = getattr(info, "st_file_attributes", 0)
            if stat.S_ISLNK(info.st_mode) and blobs is not None and path.resolve().parent == blobs:
                files.append(path)
                continue
            if not stat.S_ISREG(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return ()
            files.append(path)
        if protect_selection and files and any(item.key == key for item in models.model_items(root)):
            return ()
        return tuple(files)
    except (OSError, RuntimeError, ValueError):
        return ()


def _gguf_resource(
    root: Path, item: InstallationItem, path: Path, asset: QwenAsset,
    group_pair: tuple[str, str], description_pair: tuple[str, str],
    *, section: Literal["models", "runtimes"] = "models", english: bool = False,
) -> SetupResource:
    version = asset.url.split("/resolve/", 1)[1].split("/", 1)[0]
    part = models._download_partial_path(path, asset)
    return _localized_resource(
        item, section, group_pair, (item.label, item.label), description_pair,
        english=english,
        expected_version=version, download_size=asset.size, source=asset.url, _location=path,
        _version=partial(_recorded_version, item, version), _partial=partial(_partial_bytes, (part,)),
        _local_files=partial(_removable_files, root, item.key, (path, part)),
    )


def _hf_paths(directory: Path, files: models._Files) -> tuple[set[Path], dict[Path, list[Path]]]:
    names = {*files.required, *files.optional}
    names.update(name for alternatives in files.alternatives for choice in alternatives for name in choice)
    for name in tuple(names):
        if name.endswith(".index.json"):
            names.update(models._index_shards(directory / name))
    targets = {directory / name for name in names}
    parts: dict[Path, list[Path]] = {}
    for path in directory.glob("*.part"):
        match = _PART_FILE.fullmatch(path.name)
        if match is not None and match[1] in names:
            parts.setdefault(directory / match[1], []).append(path)
    return targets, parts


def _hf_downloaded_bytes(directory: Path, files: models._Files) -> int:
    targets, parts = _hf_paths(directory, files)
    total = sum(max((_partial_bytes((part,)) or 0) for part in candidates) for candidates in parts.values())
    if (directory / models._PENDING_NAME).is_file():
        total += _partial_bytes(
            target for target in targets - parts.keys() if models._file_present(target)
        ) or 0
    return total


def _hf_resource(root: Path, item: InstallationItem, spec: models._Model, *, english: bool = False) -> SetupResource:
    def context():
        env = read_setup_environment(root)
        cache = models._hub_caches(root, env)[0]
        return env, models._cache_repo(cache, spec.source), cache

    def destination() -> Path:
        env, repository, cache = context()
        ready = models._ready_path(root, env, spec)
        if ready is not None:
            return ready
        if spec.target is not None:
            return spec.target
        if spec.revision is not None:
            pinned = repository / "snapshots" / spec.revision
            return pinned if pinned.is_dir() else repository
        return next(models._snapshots(cache, spec.source), repository)

    def installed_revision() -> str | None:
        env, _, _ = context()
        ready = models._ready_path(root, env, spec)
        if ready is not None and ready.parent.name == "snapshots" and models._REVISION.fullmatch(ready.name):
            return ready.name
        return None

    def downloaded_bytes() -> int | None:
        if spec.target is not None:
            directories = (spec.target,)
        elif spec.revision is not None:
            _, repository, _ = context()
            directories = (repository / "snapshots" / spec.revision,)
        else:
            _, _, cache = context()
            directories = models._snapshots(cache, spec.source)
        # The same checkpoint can have multiple cached revisions. Report one candidate.
        return max((_hf_downloaded_bytes(directory, spec.files) for directory in directories), default=0) or None

    def local_files() -> tuple[Path, ...]:
        directories = {}
        if spec.target is not None:
            directories[spec.target] = None
        env = read_setup_environment(root)
        for cache in models._hub_caches(root, env):
            if cache.is_relative_to(root):
                blobs = models._cache_repo(cache, spec.source) / "blobs"
                for snapshot in models._snapshots(cache, spec.source):
                    directories.setdefault(snapshot, blobs)

        files = []
        try:
            for directory, blobs in directories.items():
                if directory.resolve() != directory:
                    continue
                targets, parts = _hf_paths(directory, spec.files)
                files.extend(_removable_files(root, item.key, (
                    *sorted(targets), *(path for candidates in parts.values() for path in candidates),
                    directory / models._PENDING_NAME,
                ), protect_selection=False, blobs=blobs))
        except (OSError, ValueError):
            return ()
        return tuple(files)

    if item.key in _OCR_LABELS:
        suffix = " (ONNX)" if spec.revision is not None else ""
        label_pair = (_OCR_LABELS[item.key] + suffix, _OCR_LABELS_EN[item.key] + suffix)
        if item.key.endswith("-det"):
            purpose_pair = ("Tìm vùng chữ trong ảnh chụp.", "Finds text regions in captured frames.")
        else:
            purpose_pair = ("Đọc chữ trong vùng đã tìm thấy.", "Recognizes text inside detected regions.")
    else:
        label_pair = (_TRANSLATION_LABELS[item.key], _TRANSLATION_LABELS_EN[item.key])
        purpose_pair = ("Dịch văn bản cho quy trình Live Trans.", "Translates text for the Live Trans pipeline.")
    if item.key == _TEXT_HOOK_DET_KEY:
        group_pair = (_FLASH_GROUP, _FLASH_GROUP_EN)
        purpose_pair = (
            "Tìm vị trí chữ cho Text Hook và Qwen Vision.",
            "Locates text regions for Text Hook and Qwen Vision.",
        )
    elif item.key in _FLASH_KEYS:
        group_pair = (_FLASH_GROUP, _FLASH_GROUP_EN)
    elif item.key in _OCR_LABELS:
        group_pair = (_OCR_GROUP, _OCR_GROUP_EN)
    else:
        group_pair = (_NLLB_GROUP, _NLLB_GROUP_EN)
    return _localized_resource(
        item, "models", group_pair, label_pair, purpose_pair,
        english=english,
        expected_version=spec.revision, source=f"https://huggingface.co/{spec.source}", _location=destination,
        _version=installed_revision, _partial=downloaded_bytes,
        _local_files=local_files if item.key not in _FLASH_KEYS else None,
    )


def _runtime_resource(root: Path, item: InstallationItem, *, english: bool = False) -> SetupResource:
    version = models._QWEN_RUNTIME_RELEASE
    path = models.qwen_server_path(root).parent
    archive = models._qwen_runtime_archive(root)
    asset = models._QWEN_RUNTIME_ASSET
    partial_archive = models._download_partial_path(archive, asset)

    def downloaded_bytes():
        return asset.size if models._same_size(archive, asset.size) else _partial_bytes((partial_archive,))

    def local_files():
        if not _ready(item):
            return ()
        manifest = path / "installed.json"
        try:
            names = json.loads(manifest.read_text(encoding="utf-8"))
            installed = [
                path / name for name in names
                if models._FILENAME.fullmatch(name) and (name.endswith(".dll") or name == "llama-server.exe")
            ]
        except (OSError, ValueError, TypeError):
            return ()
        return _removable_files(root, item.key, (manifest, *installed, archive, partial_archive))

    return _localized_resource(
        item, "runtimes", (_QWEN_RUNTIME_GROUP, _QWEN_RUNTIME_GROUP_EN), (item.label, item.label),
        (
            "Chạy Qwen qua llama.cpp Vulkan, hỗ trợ cả Vision.",
            "Runs Qwen via llama.cpp Vulkan, with Vision support.",
        ),
        english=english,
        expected_version=version, download_size=asset.size,
        source=models._QWEN_RUNTIME_URL, _location=path, _version=partial(_recorded_version, item, version),
        _partial=downloaded_bytes, _local_files=local_files,
    )


def _cuda_runtime_resource(root: Path, item: InstallationItem, *, english: bool = False) -> SetupResource:
    version = models._QWEN_RUNTIME_RELEASE
    path = models.qwen_cuda_server_path(root).parent
    llama_archive, cudart_archive = models._qwen_cuda_archives(root)
    llama_asset = models._QWEN_CUDA_ASSET
    cudart_asset = models._QWEN_CUDART_ASSET
    llama_part = models._download_partial_path(llama_archive, llama_asset)
    cudart_part = models._download_partial_path(cudart_archive, cudart_asset)
    total_size = llama_asset.size + cudart_asset.size

    def downloaded_bytes():
        done = 0
        done += llama_asset.size if models._same_size(llama_archive, llama_asset.size) else (_partial_bytes((llama_part,)) or 0)
        done += cudart_asset.size if models._same_size(cudart_archive, cudart_asset.size) else (_partial_bytes((cudart_part,)) or 0)
        return done or None

    def local_files():
        if not _ready(item):
            return ()
        manifest = path / "installed.json"
        try:
            names = json.loads(manifest.read_text(encoding="utf-8"))
            installed = [
                path / name for name in names
                if models._FILENAME.fullmatch(name) and (name.endswith(".dll") or name == "llama-server.exe")
            ]
        except (OSError, ValueError, TypeError):
            return ()
        return _removable_files(
            root, item.key,
            (manifest, *installed, llama_archive, cudart_archive, llama_part, cudart_part),
        )

    return _localized_resource(
        item, "runtimes", (_QWEN_RUNTIME_GROUP, _QWEN_RUNTIME_GROUP_EN), (item.label, item.label),
        (
            "Chạy Qwen qua llama.cpp CUDA 12 cho GPU NVIDIA (tối ưu tốc độ prefill & giải mã).",
            "Runs Qwen via llama.cpp CUDA 12 for NVIDIA GPUs (optimized prefill & decoding).",
        ),
        english=english,
        expected_version=version, download_size=total_size,
        source=models._QWEN_CUDA_URL, _location=path, _version=partial(_recorded_version, item, version),
        _partial=downloaded_bytes, _local_files=local_files,
    )


def _ct2_browse_url(bundle_source: str | None, asset) -> str:
    if not bundle_source:
        return f"https://huggingface.co/{asset.repository}/tree/{asset.revision}"
    parsed = urlsplit(bundle_source)
    if parsed.hostname in {"huggingface.co", "www.huggingface.co"} and "/resolve/" in parsed.path:
        return urlunsplit(parsed._replace(path=parsed.path.replace("/resolve/", "/tree/", 1)))
    return bundle_source


def _model_resources(root: Path, items, *, english: bool = False) -> tuple[SetupResource, ...]:
    specs = models._model_specs(root)
    projectors = {models.qwen_mmproj_key(variant): variant for variant in qwen_projector_variants()}
    dflash_models = {models.qwen_dflash_key(variant): variant for variant in qwen_dflash_variants()}
    eagle3_v1_models = {models.qwen_eagle3_v1_key(variant): variant for variant in qwen_eagle3_v1_variants()}
    eagle3_v2_models = {models.qwen_eagle3_v2_key(variant): variant for variant in qwen_eagle3_v2_variants()}
    eagle3_v3_models = {models.qwen_eagle3_v3_key(variant): variant for variant in qwen_eagle3_v3_variants()}
    eagle3_v4_models = {
        models.qwen_eagle3_v4_key(variant, quant): (variant, quant)
        for variant in qwen_eagle3_v4_variants()
        for quant in qwen_eagle3_v4_quants(variant)
    }
    eagle3_v5_models = {
        models.qwen_eagle3_v5_key(variant, quant): (variant, quant)
        for variant in qwen_eagle3_v5_variants()
        for quant in qwen_eagle3_v5_quants(variant)
    }
    resources = []
    for item in items:
        if isinstance(item, models.QwenModelItem):
            qwen_group = _QWEN_GROUPS[item.variant]
            description_pair = (
                (
                    "Trọng số GGUF cho Singularity · Live Medium (3,74B · bộ từ vựng 65.536 token tối ưu dịch Nhật/Anh → Việt).",
                    "GGUF weights for Singularity · Live Medium (3.74B · 65,536-token vocab specialized for Japanese/English → Vietnamese translation).",
                )
                if item.variant == QWEN_4B_LIVE_V1
                else ("Trọng số GGUF để dịch trực tiếp với Qwen.", "GGUF weights for direct translation with Qwen.")
            )
            resource = _gguf_resource(
                root, item, models.qwen_model_path(root, item.variant, item.quant),
                qwen_asset(item.variant, item.quant), (qwen_group, qwen_group),
                description_pair,
                english=english,
            )
        elif item.key in projectors:
            variant = projectors[item.key]
            qwen_group = _QWEN_GROUPS[variant]
            resource = _gguf_resource(
                root, item, models.qwen_mmproj_path(root, variant), qwen_projector(variant),
                (qwen_group, qwen_group),
                (
                    "Bộ chiếu ảnh dùng cùng phiên bản Qwen tương ứng trên Vulkan/CUDA.",
                    "Image projector paired with the matching Qwen model on Vulkan/CUDA.",
                ),
                english=english,
            )
        elif item.key in dflash_models:
            variant = dflash_models[item.key]
            asset = qwen_dflash_asset(variant)
            path = models.qwen_dflash_path(root, variant)
            resource = _gguf_resource(
                root, item, path, asset, (_QWEN_ACCEL_GROUP, _QWEN_ACCEL_GROUP_EN),
                (
                    "Tùy chọn · Model nháp DFlash (+2.2 GiB VRAM, cần GPU ≥ 8 GB; tăng tốc tiếng Anh/Code, chưa tối ưu cho dịch tiếng Việt).",
                    "Optional · DFlash draft model (+2.2 GiB VRAM, requires ≥ 8 GB GPU; tuned for English/Code, not optimized for Vietnamese translation).",
                ),
                section="runtimes", english=english,
            )
        elif item.key in eagle3_v1_models:
            variant = eagle3_v1_models[item.key]
            asset = qwen_eagle3_v1_asset(variant)
            path = models.qwen_eagle3_v1_path(root, variant)
            resource = _gguf_resource(
                root, item, path, asset, (_QWEN_ACCEL_GROUP, _QWEN_ACCEL_GROUP_EN),
                (
                    "Tùy chọn · Model nháp Live EAGLE 3 v1 chuyên dịch Nhật/Anh → Việt cho Qwen 4B (~138 MiB, chạy gọn trên GPU 6 GB).",
                    "Optional · Live EAGLE 3 v1 draft model tuned for Japanese/English → Vietnamese on Qwen 4B (~138 MiB, fits 6 GB GPUs).",
                ),
                section="runtimes", english=english,
            )
        elif item.key in eagle3_v2_models:
            variant = eagle3_v2_models[item.key]
            asset = qwen_eagle3_v2_asset(variant)
            path = models.qwen_eagle3_v2_path(root, variant)
            resource = _gguf_resource(
                root, item, path, asset, (_QWEN_ACCEL_GROUP, _QWEN_ACCEL_GROUP_EN),
                (
                    "Tùy chọn · Model nháp Live EAGLE 3 v2 thế hệ mới cho Qwen 4B (~178 MiB, nhanh hơn v1 10–21% trên Vulkan 6 GB, khuyến nghị cho UD-Q5_K_XL).",
                    "Optional · Next-generation Live EAGLE 3 v2 draft model for Qwen 4B (~178 MiB, 10–21% faster than v1 on 6 GB Vulkan, recommended for UD-Q5_K_XL).",
                ),
                section="runtimes", english=english,
            )
        elif item.key in eagle3_v3_models:
            variant = eagle3_v3_models[item.key]
            asset = qwen_eagle3_v3_asset(variant)
            path = models.qwen_eagle3_v3_path(root, variant)
            resource = _gguf_resource(
                root, item, path, asset, (_QWEN_ACCEL_GROUP, _QWEN_ACCEL_GROUP_EN),
                (
                    "Tùy chọn · Model nháp Live EAGLE 3 v3 compact cho Qwen 4B (~129 MiB, vocab nháp 24.576 token, full RoPE 10M).",
                    "Optional · Compact Live EAGLE 3 v3 draft model for Qwen 4B (~129 MiB, 24,576-token draft vocab, full 10M RoPE).",
                ),
                section="runtimes", english=english,
            )
        elif item.key in eagle3_v4_models:
            variant, quant = eagle3_v4_models[item.key]
            asset = qwen_eagle3_v4_asset(variant, quant)
            path = models.qwen_eagle3_v4_path(root, variant, quant)
            resource = _gguf_resource(
                root, item, path, asset, (_SINGULARITY_ACCEL_GROUP, _SINGULARITY_ACCEL_GROUP_EN),
                (
                    f"Tùy chọn · Model nháp Live EAGLE 3 v4 ({quant}) cho Singularity · Live Medium {quant} (vocab 65.536 token, không dùng cho Qwen từ Ultimate trở xuống).",
                    f"Optional · Live EAGLE 3 v4 ({quant}) draft model for Singularity · Live Medium {quant} (65,536-token vocab; not compatible with Qwen up to Ultimate).",
                ),
                section="runtimes", english=english,
            )
        elif item.key in eagle3_v5_models:
            variant, quant = eagle3_v5_models[item.key]
            asset = qwen_eagle3_v5_asset(variant, quant)
            path = models.qwen_eagle3_v5_path(root, variant, quant)
            resource = _gguf_resource(
                root, item, path, asset, (_SINGULARITY_ACCEL_GROUP, _SINGULARITY_ACCEL_GROUP_EN),
                (
                    f"Tùy chọn · Model nháp Live EAGLE 3 v5 ({quant}) khớp lượng tử cho Singularity · Live Medium {quant} (tốc độ cao nhất, vocab 65.536 token, không dùng cho Qwen từ Ultimate trở xuống).",
                    f"Optional · Quant-aware Live EAGLE 3 v5 ({quant}) draft model for Singularity · Live Medium {quant} (fastest, 65,536-token vocab; not compatible with Qwen up to Ultimate).",
                ),
                section="runtimes", english=english,
            )
        elif item.key in CT2_ASSETS:
            asset = CT2_ASSETS[item.key]
            try:
                bundle_source = ct2_bundle_url(root, item.key)
            except RuntimeError:
                bundle_source = None  # The installer reports an invalid mirror when requested.
            flash = item.key in _FLASH_KEYS
            group_pair = (_FLASH_GROUP, _FLASH_GROUP_EN) if flash else (_NLLB_GROUP, _NLLB_GROUP_EN)
            resource = _localized_resource(
                item, "models", group_pair,
                (_TRANSLATION_LABELS[item.key], _TRANSLATION_LABELS_EN[item.key]),
                ("Bản model CTranslate2 dùng cho Live Trans.", "CTranslate2 translation bundle for Live Trans."),
                english=english,
                expected_version=asset.revision,
                download_size=ct2_download_size(item.key),
                source=_ct2_browse_url(bundle_source, asset),
                _location=ct2_checkpoint_path(root, item.key),
                _version=partial(_recorded_version, item, asset.revision),
                _partial=partial(ct2_downloaded_bytes, root, item.key),
                _local_files=None if flash else partial(ct2_checkpoint_files, root, item.key),
            )
        elif item.key in specs:
            resource = _hf_resource(root, item, specs[item.key], english=english)
        elif item.key == models.QWEN_CUDA_RUNTIME_KEY:
            resource = _cuda_runtime_resource(root, item, english=english)
        else:
            resource = _runtime_resource(root, item, english=english)
        resources.append(resource)
    return tuple(sorted(
        resources,
        key=lambda resource: _MODEL_GROUP_ORDER.get(resource.group_vi or resource.group, len(_MODEL_GROUP_ORDER)),
    ))


def _library_resources(root: Path, items, *, english: bool = False) -> tuple[SetupResource, ...]:
    runtime = root / "models" / "live-runtime"
    main_pins = {
        pin.name: pin for filename in ("requirements.txt", "requirements-nodeps.txt")
        for pin in libraries._read_pins(root / filename)
    }
    live_pins = {pin.name: pin for pin in libraries._read_pins(root / "requirements-live.txt")}

    @cache
    def live_paths():
        return libraries._live_paths(root, runtime)

    def distribution(name, live):
        return libraries._distribution(name, live_paths() if live else None)

    def version_for(name, live):
        wheel = distribution(name, live)
        return wheel.version if wheel is not None else None

    def path_for(name, live):
        wheel = distribution(name, live)
        if wheel is not None:
            return Path(wheel.locate_file("")).resolve()
        return runtime if live else Path(sysconfig.get_path("purelib"))

    resources = []
    for item in items:
        environment, name = item.key.split(":", 1)
        live = environment == "live"
        pins = live_pins if live else main_pins
        version = pins[name].version if name in pins else None
        if not live:
            group_pair = ("Python của app", "App Python")
        elif name in _LIVE_OCR_PACKAGES:
            group_pair = ("Live Trans · OCR và xử lý ảnh", "Live Trans · OCR & Image Processing")
        else:
            group_pair = ("Live Trans · Dịch và suy luận", "Live Trans · Translation & Inference")
        purpose_pair = (
            ("Gói Python cho tiến trình dịch trực tiếp.", "Python package for the live translation worker.")
            if live else (f"Gói Python cho ứng dụng {APP_NAME}.", f"Python package for the {APP_NAME} app.")
        )
        resources.append(_localized_resource(
            item, "libraries", group_pair, (name, name), purpose_pair,
            english=english,
            expected_version=version,
            source=f"https://pypi.org/project/{name}/", _location=partial(path_for, name, live),
            _version=partial(version_for, name, live),
        ))
    return tuple(resources)


def _webview2_version() -> str | None:
    if sys.platform != "win32":
        return None
    import winreg

    key = r"Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            try:
                with winreg.OpenKey(hive, key, 0, winreg.KEY_READ | view) as handle:
                    version, _ = winreg.QueryValueEx(handle, "pv")
                if isinstance(version, str) and version.strip() not in ("", "0.0.0.0"):
                    return version.strip()
            except OSError:
                continue
    return None


def _vc_redist_x64_version() -> str | None:
    if sys.platform != "win32":
        return None
    import winreg

    key = r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key, 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as handle:
            installed, _ = winreg.QueryValueEx(handle, "Installed")
            version, _ = winreg.QueryValueEx(handle, "Version")
    except OSError:
        return None
    if installed == 1 and isinstance(version, str):
        return version.strip().removeprefix("v")
    return None


def _vc_redist_x64_ready() -> bool:
    version = _vc_redist_x64_version()
    if not version or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:\.[0-9]+)?", version):
        return False
    return tuple(map(int, version.split(".")[:3])) >= _VC_REDIST_X64_MINIMUM


def _system_resources(root: Path, *, english: bool = False) -> tuple[SetupResource, ...]:
    def worker_path():
        env = read_setup_environment(root)
        executable = libraries._live_executable(root, env)
        found = shutil.which(executable, path=env.get("PATH"))
        return Path(found).absolute() if found is not None else None

    def worker_version():
        path = worker_path()
        if path == Path(sys.executable).absolute():
            return ".".join(map(str, sys.version_info[:3]))
        return None

    def read_only(progress):
        raise PermissionError(
            "Install system components outside Model Manager."
            if english else "Cài đặt thành phần hệ thống bên ngoài Setup Manager."
        )

    webview = InstallationItem(
        "system:webview2", "Microsoft Edge WebView2", "library",
        lambda: _webview2_version() is not None, read_only, optional=True,
    )
    vc_redist = InstallationItem(
        VC_REDIST_X64_KEY, "Microsoft Visual C++ v14 Redistributable (x64)", "library",
        _vc_redist_x64_ready, read_only, optional=True,
    )
    worker_label_pair = ("Python của Live Trans", "Live Trans Python")
    worker = InstallationItem(
        "system:live-python", worker_label_pair[1] if english else worker_label_pair[0], "library",
        lambda: worker_path() is not None, read_only, optional=True,
    )
    return (
        _localized_resource(
            webview, "libraries", ("Windows", "Windows"), (webview.label, webview.label),
            (
                "Bộ chạy của Windows cho cửa sổ cài đặt WebView.",
                "Windows runtime for the WebView settings window.",
            ),
            english=english,
            installable=False, _version=_webview2_version,
            source="https://developer.microsoft.com/microsoft-edge/webview2/",
        ),
        _localized_resource(
            vc_redist, "libraries", ("Windows", "Windows"), (vc_redist.label, vc_redist.label),
            (
                "Runtime cho Text Hook. Tải và cài bằng bộ cài chính thức của Microsoft nếu máy chưa có.",
                "Runtime for Text Hook. Download and install using Microsoft's official installer if missing.",
            ),
            english=english,
            expected_version="≥ " + ".".join(map(str, _VC_REDIST_X64_MINIMUM)),
            installable=False, _version=_vc_redist_x64_version, source=_VC_REDIST_X64_URL,
        ),
        _localized_resource(
            worker, "runtimes", ("Môi trường Live Trans", "Live Trans Environment"), worker_label_pair,
            (
                "Trình thông dịch Python mà tiến trình Live Trans sử dụng.",
                "Python interpreter used by the Live Trans worker process.",
            ),
            english=english,
            installable=False, _location=worker_path, _version=worker_version,
        ),
    )


def build_setup_catalog(root: Path, *, lang: str = "VI") -> SetupCatalog:
    """Compose the existing installers with metadata without scanning for readiness."""
    english = lang.upper().startswith("EN")
    root = root.resolve()
    settings = OCRSettings.load(root)
    library_items = tuple(libraries.library_items(root))
    required_libraries = tuple(item for item in library_items if not item.optional)
    quick_libraries = tuple(item for item in library_items if item.key != f"live:{libraries._CT2_CUDA}")
    active_models = tuple(models.model_items(root, settings))
    flash_models = active_models if settings == PRESETS["Flash"] else tuple(models.model_items(root, PRESETS["Flash"]))
    model_inventory = models.model_items(root, settings, include_optional=True)
    active = {item.key: item for item in active_models}
    hook_detector = next(item for item in model_inventory if item.key == _TEXT_HOOK_DET_KEY)
    hook_detector = replace(hook_detector, optional=False)
    active[hook_detector.key] = hook_detector
    quick_models = {item.key: item for item in flash_models}
    quick_models[hook_detector.key] = hook_detector
    all_models = tuple(
        active[item.key] if item.key in active else (item if item.optional else replace(item, optional=True))
        for item in model_inventory
    )
    # The original preset lists still identify installs made before Tiny Det was required.
    return SetupCatalog(
        (
            *_model_resources(root, all_models, english=english),
            *_library_resources(root, library_items, english=english),
            *_system_resources(root, english=english),
        ),
        (*required_libraries, *active.values()), (*quick_libraries, *quick_models.values()),
        root / "models" / ".setup-initialized", required_libraries, active_models, flash_models,
    )
