"""Offline model inventory and explicit, verified downloads for MangaLens."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import re
from shutil import copyfileobj
import ssl
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile, is_zipfile

from core.translation.live_ct2_assets import CT2_ASSETS, ct2_checkpoint_ready, install_ct2_checkpoint
from core.settings.ocr_settings import (
    DEFAULT_JA_MODEL, FLOW_DIRECT, FLOW_NLLB_VINAI, JA_MODEL_KEYS, OCR_SIZES,
    QWEN_2B, QWEN_4B, QWEN_4B_LIVE_V1, QWEN_9B, QWEN_27B, QWEN_BACKEND_CUDA,
    VISION_DET_SIZE, VISION_SCRIPT_REC_SIZE, OCRSettings, ocr_model_key,
)
from core.translation.qwen_assets import (
    DEFAULT_QWEN_QUANT, QwenAsset, qwen_asset, qwen_dflash_asset, qwen_dflash_variants,
    qwen_eagle3_asset, qwen_eagle3_v1_asset, qwen_eagle3_v1_variants,
    qwen_eagle3_v2_asset, qwen_eagle3_v2_variants,
    qwen_eagle3_v3_asset, qwen_eagle3_v3_variants,
    qwen_eagle3_v4_asset, qwen_eagle3_v4_quants, qwen_eagle3_v4_variants,
    qwen_eagle3_v5_asset, qwen_eagle3_v5_quants, qwen_eagle3_v5_variants,
    qwen_light_projector, qwen_projector, qwen_projector_variants, qwen_quant_options,
)
from core.setup.setup_environment import read_setup_environment
from core.setup.setup_types import DownloadCertificateError, DownloadInterrupted, InstallationItem, Progress


_MITSUA = "Mitsua/elan-mt-bt-ja-en"
_NLLB = "facebook/nllb-200-distilled-600M"
_NLLB_CUSTOM = "belumind/nllb-trilingual-en-vi-ja-onnx"
_NLLB_CUSTOM_REVISION = "ba0c7ead1b04a9a6f063f03e733fce297308ac54"
NLLB_CUSTOM_MODEL_KEY = "translate-ja-vi-nllb-custom"
NLLB_ONNX_FILES = (
    "encoder_model_quantized.onnx", "decoder_model_quantized.onnx", "decoder_with_past_model_quantized.onnx",
)
_VINAI = "vinai/vinai-translate-en2vi-v2"
QWEN_MODEL_KEY = "live-translate-qwen"
QWEN_2B_MODEL_KEY = "live-translate-qwen-2b"
QWEN_9B_MODEL_KEY = "live-translate-qwen-9b"
QWEN_27B_MODEL_KEY = "live-translate-qwen-27b"
QWEN_4B_LIVE_V1_MODEL_KEY = "live-translate-qwen-4b-live-v1"
QWEN_RUNTIME_KEY = "live-qwen-runtime"
QWEN_CUDA_RUNTIME_KEY = "live-qwen-cuda-runtime"
_QWEN_RUNTIME_RELEASE = "b13024"
_QWEN_RUNTIME_ZIP = f"llama-{_QWEN_RUNTIME_RELEASE}-bin-win-vulkan-x64.zip"
_QWEN_RUNTIME_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{_QWEN_RUNTIME_RELEASE}/{_QWEN_RUNTIME_ZIP}"
_QWEN_CUDA_ZIP = f"llama-{_QWEN_RUNTIME_RELEASE}-bin-win-cuda-12.4-x64.zip"
_QWEN_CUDA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{_QWEN_RUNTIME_RELEASE}/{_QWEN_CUDA_ZIP}"
_QWEN_CUDART_ZIP = "cudart-llama-bin-win-cuda-12.4-x64.zip"
_QWEN_CUDART_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{_QWEN_RUNTIME_RELEASE}/{_QWEN_CUDART_ZIP}"
_RUNTIME_REQUIRED = {
    "llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "llama.dll",
    "ggml-base.dll", "ggml-vulkan.dll", "ggml.dll", "mtmd.dll",
}
_CUDA_RUNTIME_REQUIRED = {
    "llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "llama.dll",
    "ggml-base.dll", "ggml-cuda.dll", "ggml.dll", "mtmd.dll",
    "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll",
}
_OPTIONAL_MODEL_KEYS = {
    JA_MODEL_KEYS["nllb"],
    *(ocr_model_key(role, size) for size in OCR_SIZES if size != "small" for role in ("det", "rec")),
}
_CHUNK_SIZE = 1024 * 1024
_PENDING_NAME = ".mangalens-setup.pending"
_FILENAME = re.compile(r"[\w.-]+", re.ASCII)
_REVISION = re.compile(r"[a-f0-9]{40}")
_WEIGHTS = (("model.safetensors",), ("model.safetensors.index.json",),
            ("pytorch_model.bin",), ("pytorch_model.bin.index.json",))
_MARIAN_TOKEN = (("vocab.json", "source.spm", "target.spm"), ("tokenizer.json",))
_MBART_TOKEN = (("sentencepiece.bpe.model",), ("tokenizer.json",))


@dataclass(frozen=True)
class _Files:
    required: tuple[str, ...]
    alternatives: tuple[tuple[tuple[str, ...], ...], ...] = ()
    optional: tuple[str, ...] = ()


_PROFILES = {
    "marian": _Files(("config.json",), (_WEIGHTS, _MARIAN_TOKEN), (
        "generation_config.json", "tokenizer_config.json", "special_tokens_map.json",
    )),
    "mbart": _Files(("config.json",), (_WEIGHTS, _MBART_TOKEN), (
        "generation_config.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    )),
    "nllb": _Files(("config.json",), (_WEIGHTS, (("tokenizer.json",), ("sentencepiece.bpe.model",))), (
        "generation_config.json", "tokenizer_config.json", "special_tokens_map.json",
    )),
    "nllb-onnx": _Files(
        ("config.json", "tokenizer.json", "tokenizer_config.json", *NLLB_ONNX_FILES),
        optional=("special_tokens_map.json",),
    ),
    "live-ocr-onnx": _Files(("inference.onnx", "inference.yml")),
}

_OCR_ONNX_REVISIONS = {
    ("tiny", "det"): "2ba1506c0380b8f0b03dd142459aac66d4421f6c",
    ("tiny", "rec"): "2612ab37152ae0a677521bae4e1e3d4fb4cf7c30",
    ("small", "det"): "28fe5895c24fd108c19eb3e8479f4ab385fbfc62",
    ("small", "rec"): "b8f84f0b80c529de40b4fbb3544b84fa7233a513",
    ("medium", "det"): "61323801669c338b7891481ec7bac61ce31b576a",
    ("medium", "rec"): "50c7eacafc52fa7bcf4194e8cd08e46f8558504b",
}


@dataclass(frozen=True)
class _Model:
    key: str
    label: str
    source: str
    files: _Files
    target: Path | None = None
    revision: str | None = None


@dataclass(frozen=True)
class _RemoteFile:
    size: int
    checksum: str


_QWEN_VARIANTS = {
    QWEN_2B: (QWEN_2B_MODEL_KEY, "Qwen3.5-2B"),
    QWEN_4B: (QWEN_MODEL_KEY, "Qwen3.5-4B"),
    QWEN_9B: (QWEN_9B_MODEL_KEY, "Qwen3.5-9B"),
    QWEN_27B: (QWEN_27B_MODEL_KEY, "Qwen3.8-27B"),
    QWEN_4B_LIVE_V1: (QWEN_4B_LIVE_V1_MODEL_KEY, "Qwen3.5-4B-Live-Trans-v1"),
}
_QWEN_DISPLAY_NAMES = {
    QWEN_4B_LIVE_V1: "Singularity · Live Medium",
}
_QWEN_RUNTIME_ASSET = _RemoteFile(38680276, "7eca536aa65ffae82f83f9a5880ba1d72366c239e43fb3a99be3938e3adf591f")
_QWEN_CUDA_ASSET = _RemoteFile(375835910, "47555ce07319915e0507e4773ca40620c09b728c11d9d283e83362502a97b59f")
_QWEN_CUDART_ASSET = _RemoteFile(391443627, "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6")


@dataclass(frozen=True, kw_only=True)
class QwenModelItem(InstallationItem):
    variant: str
    quant: str
    download_size: int


def _qwen_model_key(variant: str, quant: str) -> str:
    key, _ = _QWEN_VARIANTS[variant]
    return key if quant == DEFAULT_QWEN_QUANT else f"{key}-{quant.lower()}"


def _path(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def _hub_caches(root: Path, env: dict[str, str]) -> tuple[Path, ...]:
    home = _path(root, env.get("HF_HOME") or "models")
    current = _path(root, env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE") or home / "hub")
    user_cache = _path(root, env.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    # The singular directory was used by earlier MangaLens versions.
    return tuple(dict.fromkeys((
        current, _path(root, env.get("TRANSFORMERS_CACHE") or current),
        root / "models" / "hub", root / "model" / "hub", user_cache / "huggingface" / "hub",
    )))


def _model_specs(root: Path) -> dict[str, _Model]:
    models = [
        _Model(JA_MODEL_KEYS[DEFAULT_JA_MODEL], "Japanese → English (Mitsua ElanMT)", _MITSUA, _PROFILES["marian"]),
        _Model("live-translate-en-vi", "English → Vietnamese (VinAI Translate v2)", _VINAI, _PROFILES["mbart"]),
        _Model(JA_MODEL_KEYS["nllb"], "Japanese → English (NLLB-200 Distilled 600M)", _NLLB, _PROFILES["nllb"]),
        _Model(NLLB_CUSTOM_MODEL_KEY, "Japanese → Vietnamese (NLLB Custom ONNX)", _NLLB_CUSTOM,
               _PROFILES["nllb-onnx"], revision=_NLLB_CUSTOM_REVISION),
    ]
    for size in OCR_SIZES:
        for role in ("det", "rec"):
            name = f"PP-OCRv6_{size}_{role}_onnx"
            models.append(_Model(
                ocr_model_key(role, size), f"Live OCR ({name})", f"PaddlePaddle/{name}",
                _PROFILES["live-ocr-onnx"], root / "models" / "live-ocr" / name,
                _OCR_ONNX_REVISIONS[(size, role)],
            ))
    return {model.key: model for model in models}


def _file_present(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            header = stream.read(128)
            if not header or header.startswith(b"version https://git-lfs.github.com/spec/") or header.lstrip().lower().startswith((b"<html", b"<!doctype html")):
                return False
            if path.suffix == ".json":
                stream.seek(0)
                return isinstance(json.load(stream), dict)
            if path.suffix == ".safetensors":
                header_size = int.from_bytes(header[:8], "little")
                size = path.stat().st_size
                if not 0 < header_size <= min(size - 8, 100_000_000):
                    return False
                stream.seek(8)
                tensors = json.loads(stream.read(header_size))
                offsets = [tensor["data_offsets"][1] for key, tensor in tensors.items() if key != "__metadata__"]
                return bool(offsets) and size == 8 + header_size + max(offsets)
            if path.suffix in {".bin", ".pt"} and header.startswith(b"PK\x03\x04"):
                return is_zipfile(stream)
            return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return False


def _index_shards(path: Path) -> tuple[str, ...]:
    try:
        weight_map = json.loads(path.read_bytes())["weight_map"]
        names = tuple(dict.fromkeys(weight_map.values()))
        if names and all(_FILENAME.fullmatch(name)
                         and name.endswith((".safetensors", ".bin")) for name in names):
            return names
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return ()


def _has_files(directory: Path, files: _Files) -> bool:
    if (directory / _PENDING_NAME).exists():
        return False

    def present(name):
        path = directory / name
        if not _file_present(path):
            return False
        if name.endswith(".index.json"):
            shards = _index_shards(path)
            return bool(shards) and all(_file_present(directory / shard) for shard in shards)
        return True

    return all(map(present, files.required)) and all(
        any(all(map(present, choice)) for choice in alternatives) for alternatives in files.alternatives
    )


def _cache_repo(cache: Path, repo: str) -> Path:
    return cache / ("models--" + repo.replace("/", "--"))


def _snapshots(cache: Path, source: str):
    repo = _cache_repo(cache, source)
    try:
        current = (repo / "refs" / "main").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        current = ""
    if _REVISION.fullmatch(current):
        yield repo / "snapshots" / current
    for snapshot in sorted((repo / "snapshots").glob("*"), reverse=True):
        if snapshot.name != current and _REVISION.fullmatch(snapshot.name):
            yield snapshot


_readiness_snapshot: ContextVar[dict | None] = ContextVar("setup_model_readiness", default=None)


@contextmanager
def model_readiness_snapshot():
    """Reuse resolved models while collecting one UI status, then forget them."""
    if _readiness_snapshot.get() is not None:
        yield
        return
    token = _readiness_snapshot.set({})
    try:
        yield
    finally:
        _readiness_snapshot.reset(token)


def _ready_path(root: Path, env: dict[str, str], model: _Model) -> Path | None:
    caches = _hub_caches(root, env)
    snapshot = _readiness_snapshot.get()
    if snapshot is None:
        return _find_ready_path(caches, model)
    key = (caches, model)
    if key not in snapshot:
        snapshot[key] = _find_ready_path(caches, model)
    return snapshot[key]


def _find_ready_path(caches: tuple[Path, ...], model: _Model) -> Path | None:
    if model.target is not None and _has_files(model.target, model.files):
        return model.target
    if model.revision is not None:
        for cache in caches:
            location = _cache_repo(cache, model.source) / "snapshots" / model.revision
            if location.is_dir() and _has_files(location, model.files):
                return location
        return None
    for cache in caches:
        for location in _snapshots(cache, model.source):
            if _has_files(location, model.files):
                return location
    return None


def ocr_model_ready(root: Path, role: str, size: str) -> bool:
    root = root.resolve()
    model = _model_specs(root)[ocr_model_key(role, size)]
    return _ready_path(root, read_setup_environment(root), model) is not None


def resolve_model(root: Path, key: str) -> str:
    """Return the same local model that setup checked, or the configured source."""
    root = root.resolve()
    env = read_setup_environment(root)
    model = _model_specs(root)[key]
    found = _ready_path(root, env, model)
    if found is not None:
        return str(found)
    if model.target is not None:
        return str(model.target)
    return model.source


def qwen_model_path(root: Path, variant: str = QWEN_4B, quant: str = DEFAULT_QWEN_QUANT) -> Path:
    qwen_asset(variant, quant)
    _, name = _QWEN_VARIANTS[variant]
    return root / "model" / f"{name}-{quant}.gguf"


def qwen_mmproj_path(root: Path, variant: str) -> Path:
    light = qwen_light_projector(variant)
    if light is not None:
        light_path = root / "model" / light.filename
        if _gguf_ready(light_path, light):
            return light_path
    return root / "model" / qwen_projector(variant).filename


def qwen_mmproj_key(variant: str) -> str:
    return f"live-qwen-mmproj-{variant}"


def qwen_dflash_key(variant: str) -> str:
    return f"live-qwen-dflash-{variant}"


def qwen_dflash_path(root: Path, variant: str) -> Path | None:
    asset = qwen_dflash_asset(variant)
    return (root / "model" / asset.filename) if asset is not None else None


def qwen_eagle3_v1_key(variant: str) -> str:
    return f"live-qwen-eagle3-v1-{variant}"


def qwen_eagle3_v2_key(variant: str) -> str:
    return f"live-qwen-eagle3-v2-{variant}"


def qwen_eagle3_v3_key(variant: str) -> str:
    return f"live-qwen-eagle3-v3-{variant}"


def qwen_eagle3_v4_key(variant: str, quant: str = DEFAULT_QWEN_QUANT) -> str:
    return f"live-qwen-eagle3-v4-{variant}-{quant.lower()}"


def qwen_eagle3_v5_key(variant: str, quant: str = DEFAULT_QWEN_QUANT) -> str:
    return f"live-qwen-eagle3-v5-{variant}-{quant.lower()}"


def qwen_eagle3_v1_path(root: Path, variant: str) -> Path | None:
    asset = qwen_eagle3_v1_asset(variant)
    return (root / "model" / asset.filename) if asset is not None else None


def qwen_eagle3_v2_path(root: Path, variant: str) -> Path | None:
    asset = qwen_eagle3_v2_asset(variant)
    return (root / "model" / asset.filename) if asset is not None else None


def qwen_eagle3_v3_path(root: Path, variant: str) -> Path | None:
    asset = qwen_eagle3_v3_asset(variant)
    return (root / "model" / asset.filename) if asset is not None else None


def qwen_eagle3_v4_path(root: Path, variant: str, quant: str = DEFAULT_QWEN_QUANT) -> Path | None:
    asset = qwen_eagle3_v4_asset(variant, quant)
    return (root / "model" / asset.filename) if asset is not None else None


def qwen_eagle3_v5_path(root: Path, variant: str, quant: str = DEFAULT_QWEN_QUANT) -> Path | None:
    asset = qwen_eagle3_v5_asset(variant, quant)
    return (root / "model" / asset.filename) if asset is not None else None


def qwen_eagle3_v4_label(variant: str, quant: str = DEFAULT_QWEN_QUANT) -> str:
    target = _QWEN_DISPLAY_NAMES.get(variant, f"Qwen {variant.upper()}")
    return f"Live EAGLE 3 v4 · {quant} ({target})"


def qwen_eagle3_v5_label(variant: str, quant: str = DEFAULT_QWEN_QUANT) -> str:
    target = _QWEN_DISPLAY_NAMES.get(variant, f"Qwen {variant.upper()}")
    return f"Live EAGLE 3 v5 · {quant} ({target})"


def qwen_eagle3_path(root: Path, variant: str) -> Path | None:
    asset = qwen_eagle3_asset(variant)
    return (root / "model" / asset.filename) if asset is not None else None


def qwen_server_path(root: Path) -> Path:
    return root / "models" / "live-qwen-runtime" / f"{_QWEN_RUNTIME_RELEASE}-vulkan" / "llama-server.exe"


def qwen_cuda_server_path(root: Path) -> Path:
    return root / "models" / "live-qwen-runtime" / f"{_QWEN_RUNTIME_RELEASE}-cuda" / "llama-server.exe"


def _qwen_runtime_archive(root: Path) -> Path:
    return qwen_server_path(root).parent.parent / _QWEN_RUNTIME_ZIP


def _qwen_cuda_archives(root: Path) -> tuple[Path, Path]:
    base = qwen_cuda_server_path(root).parent.parent
    return base / _QWEN_CUDA_ZIP, base / _QWEN_CUDART_ZIP


def _gguf_ready(path: Path, asset: QwenAsset) -> bool:
    if not _same_size(path, asset.size):
        return False
    try:
        with path.open("rb") as stream:
            return stream.read(4) == b"GGUF"
    except OSError:
        return False


def _qwen_runtime_dir_ready(directory: Path, required: set[str]) -> bool:
    try:
        files = json.loads((directory / "installed.json").read_text(encoding="utf-8"))
        return (
            isinstance(files, dict) and required.issubset(files)
            and all(
                _FILENAME.fullmatch(name) and name not in {".", ".."}
                and type(size) is int and size > 0 and _same_size(directory / name, size)
                for name, size in files.items()
            )
        )
    except (OSError, ValueError):
        return False


def _qwen_runtime_ready(root: Path) -> bool:
    return _qwen_runtime_dir_ready(qwen_server_path(root).parent, _RUNTIME_REQUIRED)


def qwen_cuda_runtime_ready(root: Path) -> bool:
    return _qwen_runtime_dir_ready(qwen_cuda_server_path(root).parent, _CUDA_RUNTIME_REQUIRED)


def _install_gguf(path: Path, asset: QwenAsset, progress: Progress) -> None:
    if not _gguf_ready(path, asset):
        _download({}, asset.url, asset, path, lambda amount: progress(amount, asset.size))
        if not _gguf_ready(path, asset):
            raise RuntimeError("The verified Qwen file is not a complete GGUF file.")


def _extract_runtime_archives(archives: tuple[Path, ...], directory: Path, required: set[str]) -> None:
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix="extract-") as temporary:
        stage = Path(temporary)
        files: dict[str, int] = {}
        for archive in archives:
            with ZipFile(archive) as bundle:
                for member in bundle.infolist():
                    name = member.filename
                    if not _FILENAME.fullmatch(name) or not (name.endswith(".dll") or name == "llama-server.exe"):
                        continue
                    target = stage / name
                    with bundle.open(member) as source, target.open("wb") as destination:
                        copyfileobj(source, destination)
                    files[name] = member.file_size
        if not required.issubset(files):
            raise RuntimeError("The llama.cpp archive is missing files required by its server.")
        (stage / "installed.json").write_text(json.dumps(files), encoding="utf-8")
        directory.mkdir(exist_ok=True)
        manifest = directory / "installed.json"
        manifest.unlink(missing_ok=True)
        for name in files:
            (stage / name).replace(directory / name)
        (stage / manifest.name).replace(manifest)


def _install_qwen_runtime(root: Path, progress: Progress) -> None:
    if _qwen_runtime_ready(root):
        return
    archive = _qwen_runtime_archive(root)
    asset = _QWEN_RUNTIME_ASSET
    _download({}, _QWEN_RUNTIME_URL, asset, archive, lambda amount: progress(amount, asset.size))
    _extract_runtime_archives((archive,), qwen_server_path(root).parent, _RUNTIME_REQUIRED)


def _install_qwen_cuda_runtime(root: Path, progress: Progress) -> None:
    if qwen_cuda_runtime_ready(root):
        return
    llama_archive, cudart_archive = _qwen_cuda_archives(root)
    total_size = _QWEN_CUDA_ASSET.size + _QWEN_CUDART_ASSET.size
    _download(
        {}, _QWEN_CUDA_URL, _QWEN_CUDA_ASSET, llama_archive,
        lambda amount: progress(amount, total_size),
    )
    _download(
        {}, _QWEN_CUDART_URL, _QWEN_CUDART_ASSET, cudart_archive,
        lambda amount: progress(_QWEN_CUDA_ASSET.size + amount, total_size),
    )
    _extract_runtime_archives(
        (llama_archive, cudart_archive), qwen_cuda_server_path(root).parent, _CUDA_RUNTIME_REQUIRED,
    )


def model_items(
    root: Path, ocr_settings: OCRSettings | None = None, *, include_optional: bool = False,
) -> list[InstallationItem]:
    """Return selected models or the startup inventory with its optional add-ons."""
    root = root.resolve()
    settings = ocr_settings or OCRSettings.load(root)
    if include_optional and settings.flow != FLOW_DIRECT:
        settings = OCRSettings()
    vision = settings.flow == FLOW_DIRECT and settings.qwen_vision
    selected = set()
    if vision:
        selected.add(ocr_model_key("det", VISION_DET_SIZE))
        if settings.game_script_enabled:
            selected.add(ocr_model_key("rec", VISION_SCRIPT_REC_SIZE))
    else:
        selected.update((ocr_model_key("det", settings.det), ocr_model_key("rec", settings.rec)))
    if settings.flow == FLOW_DIRECT:
        qwen_asset(settings.qwen_model, settings.qwen_quant)
        runtime_key = QWEN_CUDA_RUNTIME_KEY if settings.qwen_backend == QWEN_BACKEND_CUDA else QWEN_RUNTIME_KEY
        selected.update((_qwen_model_key(settings.qwen_model, settings.qwen_quant), runtime_key))
        if vision:
            selected.add(qwen_mmproj_key(settings.qwen_model))
    else:
        japanese_key = NLLB_CUSTOM_MODEL_KEY if settings.flow == FLOW_NLLB_VINAI else JA_MODEL_KEYS[settings.ja_model]
        selected.update({japanese_key, "live-translate-en-vi"})

    def check(model):
        return _ready_path(root, read_setup_environment(root), model) is not None

    def install(model, progress):
        env = read_setup_environment(root)
        if _ready_path(root, env, model) is None:
            _install(root, env, model, progress)

    items = []
    for model in _model_specs(root).values():
        if model.key not in selected and not include_optional:
            continue
        if model.key in CT2_ASSETS:
            check_model = partial(ct2_checkpoint_ready, root, model.key)
            install_model = partial(install_ct2_checkpoint, root, model.key)
        else:
            check_model = partial(check, model)
            install_model = partial(install, model)
        items.append(InstallationItem(model.key, model.label, "model", check_model, install_model,
                                      optional=model.key not in selected))
    for variant, (_, name) in _QWEN_VARIANTS.items():
        display_name = _QWEN_DISPLAY_NAMES.get(variant, name)
        for quant in qwen_quant_options(variant):
            key = _qwen_model_key(variant, quant)
            if key not in selected and not include_optional:
                continue
            path = qwen_model_path(root, variant, quant)
            asset = qwen_asset(variant, quant)
            items.append(QwenModelItem(
                key, f"{display_name} {quant}", "model", partial(_gguf_ready, path, asset),
                partial(_install_gguf, path, asset), optional=key not in selected,
                variant=variant, quant=quant, download_size=asset.size,
            ))
    for variant in qwen_projector_variants():
        key = qwen_mmproj_key(variant)
        if key not in selected and not include_optional:
            continue
        _, name = _QWEN_VARIANTS[variant]
        path = qwen_mmproj_path(root, variant)
        asset = qwen_projector(variant)
        items.append(InstallationItem(
            key, f"{name} Vision (mmproj)", "model",
            partial(_gguf_ready, path, asset), partial(_install_gguf, path, asset),
            optional=key not in selected,
        ))
    for variant in qwen_dflash_variants():
        key = qwen_dflash_key(variant)
        if key not in selected and not include_optional:
            continue
        asset = qwen_dflash_asset(variant)
        path = qwen_dflash_path(root, variant)
        if asset is not None and path is not None:
            items.append(InstallationItem(
                key, f"DFlash (Qwen {variant.upper()})", "model",
                partial(_gguf_ready, path, asset), partial(_install_gguf, path, asset),
                optional=key not in selected,
            ))
    for variant in qwen_eagle3_v1_variants():
        key = qwen_eagle3_v1_key(variant)
        if key not in selected and not include_optional:
            continue
        asset = qwen_eagle3_v1_asset(variant)
        path = qwen_eagle3_v1_path(root, variant)
        if asset is not None and path is not None:
            items.append(InstallationItem(
                key, f"Live EAGLE 3 v1 (Qwen {variant.upper()})", "model",
                partial(_gguf_ready, path, asset), partial(_install_gguf, path, asset),
                optional=key not in selected,
            ))
    for variant in qwen_eagle3_v2_variants():
        key = qwen_eagle3_v2_key(variant)
        if key not in selected and not include_optional:
            continue
        asset = qwen_eagle3_v2_asset(variant)
        path = qwen_eagle3_v2_path(root, variant)
        if asset is not None and path is not None:
            items.append(InstallationItem(
                key, f"Live EAGLE 3 v2 (Qwen {variant.upper()})", "model",
                partial(_gguf_ready, path, asset), partial(_install_gguf, path, asset),
                optional=key not in selected,
            ))
    for variant in qwen_eagle3_v3_variants():
        key = qwen_eagle3_v3_key(variant)
        if key not in selected and not include_optional:
            continue
        asset = qwen_eagle3_v3_asset(variant)
        path = qwen_eagle3_v3_path(root, variant)
        if asset is not None and path is not None:
            items.append(InstallationItem(
                key, f"Live EAGLE 3 v3 (Qwen {variant.upper()})", "model",
                partial(_gguf_ready, path, asset), partial(_install_gguf, path, asset),
                optional=key not in selected,
            ))
    for variant in qwen_eagle3_v4_variants():
        for quant in qwen_eagle3_v4_quants(variant):
            key = qwen_eagle3_v4_key(variant, quant)
            if key not in selected and not include_optional:
                continue
            asset = qwen_eagle3_v4_asset(variant, quant)
            path = qwen_eagle3_v4_path(root, variant, quant)
            if asset is not None and path is not None:
                items.append(InstallationItem(
                    key, qwen_eagle3_v4_label(variant, quant), "model",
                    partial(_gguf_ready, path, asset), partial(_install_gguf, path, asset),
                    optional=key not in selected,
                ))
    for variant in qwen_eagle3_v5_variants():
        for quant in qwen_eagle3_v5_quants(variant):
            key = qwen_eagle3_v5_key(variant, quant)
            if key not in selected and not include_optional:
                continue
            asset = qwen_eagle3_v5_asset(variant, quant)
            path = qwen_eagle3_v5_path(root, variant, quant)
            if asset is not None and path is not None:
                items.append(InstallationItem(
                    key, qwen_eagle3_v5_label(variant, quant), "model",
                    partial(_gguf_ready, path, asset), partial(_install_gguf, path, asset),
                    optional=key not in selected,
                ))
    if QWEN_RUNTIME_KEY in selected or include_optional:
        items.append(InstallationItem(
            QWEN_RUNTIME_KEY, "llama.cpp Vulkan (Qwen)", "model", partial(_qwen_runtime_ready, root),
            partial(_install_qwen_runtime, root), optional=QWEN_RUNTIME_KEY not in selected,
        ))
    if QWEN_CUDA_RUNTIME_KEY in selected or include_optional:
        items.append(InstallationItem(
            QWEN_CUDA_RUNTIME_KEY, "llama.cpp CUDA 12 (Qwen · NVIDIA)", "model",
            partial(qwen_cuda_runtime_ready, root),
            partial(_install_qwen_cuda_runtime, root), optional=QWEN_CUDA_RUNTIME_KEY not in selected,
        ))
    return items


def available_model_settings(root: Path) -> OCRSettings:
    """Use the defaults for selected add-ons whose local files are missing."""
    settings = OCRSettings.load(root)
    if settings.flow in (FLOW_DIRECT, FLOW_NLLB_VINAI):
        return settings
    missing = {
        item.key for item in model_items(root, settings)
        if item.key in _OPTIONAL_MODEL_KEYS and not item.is_ready()
    }
    return replace(
        settings,
        det="small" if ocr_model_key("det", settings.det) in missing else settings.det,
        rec="small" if ocr_model_key("rec", settings.rec) in missing else settings.rec,
        ja_model=DEFAULT_JA_MODEL if JA_MODEL_KEYS[settings.ja_model] in missing else settings.ja_model,
    )


def _open_model_url(request):
    try:
        return urlopen(request, timeout=30)
    except (URLError, ssl.SSLCertVerificationError) as error:
        reason = getattr(error, "reason", error)
        # OpenSSL codes for missing issuers or an incomplete certificate chain.
        if isinstance(reason, ssl.SSLCertVerificationError) and reason.verify_code in {2, 20, 21}:
            try:
                import certifi
            except ImportError:
                pass  # Setup may run before the user has installed its libraries.
            else:
                context = ssl.create_default_context()
                try:
                    context.load_verify_locations(cafile=certifi.where())
                except OSError as ca_error:
                    raise DownloadCertificateError("Could not load the certifi CA bundle.") from ca_error
                return urlopen(request, timeout=30, context=context)
        raise


def _request(env, url, **headers):
    request = Request(url, headers={"Accept-Encoding": "identity", **headers})
    if token := env.get("HF_TOKEN"):
        if urlsplit(url).scheme.lower() != "https":
            raise RuntimeError("HF_TOKEN can only be sent to an HTTPS model server.")
        if not token.isascii() or not token.isprintable() or " " in token:
            raise RuntimeError("The configured Hugging Face token has an invalid format.")
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        return _open_model_url(request)
    except HTTPError as error:
        error.close()
        if error.code in {408, 425, 429, 500, 502, 503, 504}:
            raise DownloadInterrupted(f"Model server temporarily returned HTTP {error.code}.") from error
        raise RuntimeError(f"Model server returned HTTP {error.code}.") from error
    except (URLError, OSError, HTTPException) as error:
        reason = getattr(error, "reason", error)
        if isinstance(reason, ssl.SSLCertVerificationError):
            host = urlsplit(url).hostname
            raise DownloadCertificateError(
                f"Could not verify the TLS certificate for {host}: {reason.verify_message}."
            ) from error
        raise DownloadInterrupted("Could not connect to the model server.") from error


def _remote_files(env, endpoint, source, requested_revision="main") -> tuple[str, dict[str, _RemoteFile]]:
    try:
        with _request(env, f"{endpoint}/api/models/{quote(source)}/revision/{requested_revision}?blobs=true") as response:
            data = json.load(response)
    except (OSError, HTTPException) as error:
        raise DownloadInterrupted("Model metadata download was interrupted.") from error
    try:
        revision = data["sha"]
        if not _REVISION.fullmatch(revision) or requested_revision not in ("main", revision):
            raise ValueError
        files = {}
        for item in data["siblings"]:
            path = item["rfilename"]
            size = item["size"]
            if size <= 0 or not _FILENAME.fullmatch(path) or path in {".", ".."}:
                continue
            lfs = item.get("lfs")
            checksum = lfs["sha256"] if lfs else item["blobId"]
            if re.fullmatch(r"[a-f0-9]{64}" if lfs else r"[a-f0-9]{40}", checksum):
                files[path] = _RemoteFile(size, checksum)
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("The model server returned invalid file metadata.") from error
    return revision, files


def _same_size(path: Path, size: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def _verified(path: Path, asset: _RemoteFile | QwenAsset) -> bool:
    if not _same_size(path, asset.size):
        return False
    with path.open("rb") as stream:
        if len(asset.checksum) == 64:
            digest = hashlib.file_digest(stream, "sha256")
        else:
            digest = hashlib.sha1(usedforsecurity=False)
            digest.update(f"blob {asset.size}\0".encode("ascii"))
            for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
    return digest.hexdigest() == asset.checksum


def _download_partial_path(target: Path, asset: _RemoteFile | QwenAsset) -> Path:
    return target.with_name(f"{target.name}.{asset.checksum}.part")


def _download(env, url, asset: _RemoteFile | QwenAsset, target: Path, update):
    if _verified(target, asset):
        update(asset.size)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = _download_partial_path(target, asset)
    offset = partial.stat().st_size if partial.is_file() else 0
    if offset >= asset.size:
        if _verified(partial, asset):
            partial.replace(target)
            update(asset.size)
            return
        partial.unlink()
        offset = 0

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with _request(env, url, **headers) as response:
        if response.status == 200:
            offset = 0
        elif response.status == 206 and offset:
            expected_range = f"bytes {offset}-{asset.size - 1}/{asset.size}"
            if response.headers.get("Content-Range") != expected_range:
                raise DownloadInterrupted("The model server returned an unexpected byte range.")
        else:
            raise RuntimeError(f"Unexpected HTTP {response.status} downloading a model.")
        update(offset)
        with partial.open("ab" if offset else "wb") as stream:
            while True:
                try:
                    chunk = response.read1(_CHUNK_SIZE)
                except (HTTPException, OSError) as error:
                    raise DownloadInterrupted("Model download was interrupted.") from error
                if not chunk:
                    break
                if offset + len(chunk) > asset.size:
                    raise RuntimeError("The model download exceeded its advertised size.")
                stream.write(chunk)
                offset += len(chunk)
                update(offset)

    if offset < asset.size:
        raise DownloadInterrupted("Model download ended before all bytes arrived.")
    if not _verified(partial, asset):
        partial.unlink()
        raise RuntimeError("The model download failed its checksum verification.")
    partial.replace(target)


def _install(root: Path, env: dict[str, str], model: _Model, progress: Progress) -> None:
    endpoint = (env.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    try:
        address = urlsplit(endpoint)
        if (address.scheme not in {"https", "http"} or not address.hostname or address.username is not None
                or address.query or address.fragment or any(char.isspace() for char in endpoint)):
            raise ValueError
        address.port  # Validate an explicitly configured port.
    except ValueError:
        raise RuntimeError("The configured model server address is invalid.") from None
    if model.revision is None:
        revision, remote = _remote_files(env, endpoint, model.source)
    else:
        revision, remote = _remote_files(env, endpoint, model.source, model.revision)
    names = list(model.files.required)
    for alternatives in model.files.alternatives:
        choice = next((choice for choice in alternatives if all(name in remote for name in choice)), None)
        if choice is None:
            raise RuntimeError("The selected model repository lacks files required by this loader.")
        names.extend(choice)
    names.extend(name for name in model.files.optional if name in remote and name not in names)
    if not all(name in remote for name in names):
        raise RuntimeError("The selected model repository lacks files required by this loader.")

    cache = _cache_repo(_hub_caches(root, env)[0], model.source)
    directory = model.target if model.target is not None else cache / "snapshots" / revision
    directory.mkdir(parents=True, exist_ok=True)
    pending = directory / _PENDING_NAME
    pending.touch()
    url = f"{endpoint}/{quote(model.source)}/resolve/{revision}"
    indexes = [name for name in names if name.endswith(".index.json")]
    completed = 0

    def transfer(name, total):
        nonlocal completed
        _download(env, f"{url}/{quote(name)}", remote[name], directory / name,
                  lambda amount: progress(completed + amount, total))
        completed += remote[name].size

    for name in indexes:
        transfer(name, None)
        shards = _index_shards(directory / name)
        if not shards or not all(shard in remote for shard in shards):
            raise RuntimeError("The selected model repository has an incomplete weight index.")
        names.extend(shard for shard in shards if shard not in names)

    total = sum(remote[name].size for name in names)
    for name in names:
        if name not in indexes:
            transfer(name, total)

    if model.target is None:
        reference = cache / "refs" / "main"
        reference.parent.mkdir(parents=True, exist_ok=True)
        temporary = reference.with_name("main.setup-part")
        temporary.write_text(revision, encoding="ascii")
        temporary.replace(reference)
    pending.unlink()
    if _ready_path(root, env, model) is None:
        raise RuntimeError("Downloaded model files failed the local completeness check.")
