"""Portable CTranslate2 translation checkpoints and their Setup installer."""

from contextlib import suppress
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import urlsplit

from core.setup.setup_environment import read_setup_environment
from core.setup.setup_types import Progress


_MANIFEST = "mangalens-source.json"
_CT2_FILES = ("config.json", "shared_vocabulary.json", "model.bin")
_FORMAT = "mangalens-ct2-float16-v1"
_BUNDLE_URL_ENV = "MANGALENS_CT2_BUNDLE_URL"
_INSTALL_LOCK = Lock()


@dataclass(frozen=True)
class CT2Asset:
    name: str
    repository: str
    revision: str
    max_positions: int
    tokenizer_files: tuple[str, ...]
    sha256s: tuple[str, ...]
    sizes: tuple[int, ...]
    bundle_repository: str
    bundle_revision: str

    @property
    def files(self) -> tuple[str, ...]:
        return (*_CT2_FILES, *self.tokenizer_files)


CT2_ASSETS = {
    "translate-ja-en": CT2Asset(
        "mitsua-ja-en", "Mitsua/elan-mt-bt-ja-en", "539f80eb05306e27a166b45e4264c7fa2eb4de97", 512,
        ("vocab.json", "source.spm", "target.spm"),
        (
            "93022870e65ce5864615f9bc688c8004a745d9cde30d2e991d2dd4513d6ade42",
            "1cf8702738af4b53e4bc2b5a4b9d9368cbf4b791eae770d71e320ca49e8bfcf1",
            "84a6a514b0b843d74efa97c2fa042ee65f0ae85eb523d65b47d20909e6489661",
            "f508b75734ee21cf16b3816b7b29dea400f1f5998f47b7695cef1979ca49e106",
            "a6824c2996a4877cae8a0240f11a112ab0e4ea1f22e54cd42179376fe558f4ff",
            "a6824c2996a4877cae8a0240f11a112ab0e4ea1f22e54cd42179376fe558f4ff",
        ),
        (234, 669014, 121581603, 881911, 792751, 792751),
        "wew571/elan-mt-bt-ja-en", "f215b0b1394d0bc6d6e01482547ce7e0c44e55a1",
    ),
    "live-translate-en-vi": CT2Asset(
        "vinai-en-vi", "vinai/vinai-translate-en2vi-v2", "82f8c91bd22e82085186b45a8a76373f5a79f667", 1024,
        ("sentencepiece.bpe.model",),
        (
            "cbeb7dd0aa4334d2037e33c877724791be991bf6aecf07207c04db23bc51a52c",
            "579cb93734380dc0b1638f07ee443090614a265e5e051d1159b97504bd90fe88",
            "e67f3f3aaac734481c7b1c2bacf02e1e86fc516adb0bec928844f837e85f28e5",
            "cdbd2277deee13a943b702c0131ea9034d00c2288f332ee0c5fea520b07ea936",
        ),
        (231, 1152829, 846413420, 1411795),
        "wew571/vinai-translate-en2vi-v2", "9aefe636c890ff64b224921c301fa3b6ae83f3b2",
    ),
    "translate-ja-en-nllb": CT2Asset(
        "nllb-ja-en", "facebook/nllb-200-distilled-600M", "f8d333a098d19b4fd9a8b18f94170487ad3f821d", 1024,
        ("tokenizer.json",),
        (
            "72901fbd8abd89fb5cf4a388f26fc681f5c4c58a1e1a88b30b879f107270e7ee",
            "768aa4170693765cb4c62fc485ea4fd954cd3e5a44bc645d11d83f41f2393776",
            "5e1cca2df761cb7e5bd9c15cd485d4267f6ccf53fcd92d0903816f4a543f00fd",
            "e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665",
        ),
        (233, 6177383, 1232266703, 17331176),
        "wew571/nllb-200-distilled-600M", "c99008571eb38c415c3fa3dd2885aa04b4a44bd7",
    ),
}


def ct2_checkpoint_path(root: Path, key: str) -> Path:
    return root / "models" / "live-ct2" / CT2_ASSETS[key].name


def _identity(asset: CT2Asset) -> dict:
    return {
        "format": _FORMAT,
        "model": asset.repository,
        "revision": asset.revision,
        "max_positions": asset.max_positions,
    }


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _expected_files(asset: CT2Asset) -> dict:
    return {
        name: {"size": size, "sha256": checksum}
        for name, size, checksum in zip(asset.files, asset.sizes, asset.sha256s, strict=True)
    }


def _manifest_bytes(asset: CT2Asset) -> bytes:
    manifest = _identity(asset) | {"files": _expected_files(asset)}
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_bundle_manifest(directory: Path, asset: CT2Asset) -> None:
    for name, info in _expected_files(asset).items():
        path = directory / name
        if path.stat().st_size != info["size"] or _sha256(path) != info["sha256"]:
            raise RuntimeError(f"Rebuilt file {name} for {asset.name} does not match the pinned bundle checksum")
    (directory / _MANIFEST).write_bytes(_manifest_bytes(asset))


def _bundle_files(directory: Path, asset: CT2Asset) -> dict:
    try:
        manifest = json.loads((directory / _MANIFEST).read_bytes())
        files = _expected_files(asset)
        if manifest != (_identity(asset) | {"files": files}):
            raise ValueError("wrong model, revision or file inventory")
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise RuntimeError(f"Invalid CTranslate2 bundle manifest for {asset.name}: {directory}") from error
    for name, info in files.items():
        path = directory / name
        try:
            if not path.is_file() or path.stat().st_size != info["size"]:
                raise ValueError(name)
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise RuntimeError(f"Invalid or incomplete CTranslate2 file: {path}") from error
    return files


def ct2_checkpoint_ready(root: Path, key: str) -> bool:
    try:
        _bundle_files(ct2_checkpoint_path(root, key), CT2_ASSETS[key])
    except RuntimeError:
        return False
    return True


def ct2_checkpoint_files(root: Path, key: str) -> tuple[Path, ...]:
    # The manifest goes first so a partial removal never looks ready.
    directory = ct2_checkpoint_path(root, key)
    paths = (directory / _MANIFEST, *(directory / name for name in CT2_ASSETS[key].files))
    return tuple(path for path in paths if path.is_file())


def require_ct2_checkpoint(root: Path, key: str) -> Path:
    if not ct2_checkpoint_ready(root, key):
        raise RuntimeError(f"Install the {CT2_ASSETS[key].name} CTranslate2 model in Setup before translating.")
    return ct2_checkpoint_path(root, key)


def cached_snapshot(
    root: Path, asset: CT2Asset, cache: Path | None = None, *, required: tuple[str, ...] = (),
) -> Path | None:
    from core.setup.setup_models import _cache_repo, _hub_caches

    caches = (cache,) if cache is not None else _hub_caches(root, read_setup_environment(root))
    for candidate in caches:
        snapshot = _cache_repo(candidate, asset.repository) / "snapshots" / asset.revision
        if all((snapshot / name).is_file() for name in (required or asset.tokenizer_files)):
            return snapshot
    return None


def stage_legacy_bundle(root: Path, key: str, stage: Path, cache: Path | None = None) -> bool:
    """Export a local conversion only if its bytes match the verified reference."""
    asset = CT2_ASSETS[key]
    legacy = ct2_checkpoint_path(root, key)
    snapshot = cached_snapshot(root, asset, cache)
    if snapshot is None:
        return False
    sources = (*(legacy / name for name in _CT2_FILES), *(snapshot / name for name in asset.tokenizer_files))
    if not all(path.is_file() for path in sources):
        return False
    for (name, info), source in zip(_expected_files(asset).items(), sources, strict=True):
        copy = stage / name
        if source.stat().st_size != info["size"]:
            return False
        copyfile(source, copy)
        if _sha256(copy) != info["sha256"]:
            return False
    (stage / _MANIFEST).write_bytes(_manifest_bytes(asset))
    return True


def ct2_bundle_url(root: Path, key: str) -> str:
    asset = CT2_ASSETS[key]
    endpoint = read_setup_environment(root).get(_BUNDLE_URL_ENV, "").rstrip("/")
    if not endpoint:
        return f"https://huggingface.co/{asset.bundle_repository}/resolve/{asset.bundle_revision}"
    try:
        address = urlsplit(endpoint)
        if (
            address.scheme != "https" or not address.hostname or address.username is not None
            or address.query or address.fragment or any(char.isspace() for char in endpoint)
        ):
            raise ValueError
        address.port
    except ValueError:
        raise RuntimeError(f"{_BUNDLE_URL_ENV} must contain an absolute HTTPS URL.") from None
    return f"{endpoint}/{asset.name}"


def _remote_inventory(asset: CT2Asset) -> dict:
    from core.setup.setup_models import _RemoteFile

    manifest = _manifest_bytes(asset)
    return {_MANIFEST: _RemoteFile(len(manifest), sha256(manifest).hexdigest())} | {
        name: _RemoteFile(info["size"], info["sha256"]) for name, info in _expected_files(asset).items()
    }


def _download_directory(root: Path, key: str) -> Path:
    return ct2_checkpoint_path(root, key).parent / ".downloads" / CT2_ASSETS[key].name


def ct2_download_size(key: str) -> int:
    return sum(file.size for file in _remote_inventory(CT2_ASSETS[key]).values())


def ct2_downloaded_bytes(root: Path, key: str) -> int | None:
    from core.setup.setup_models import _download_partial_path

    directory = _download_directory(root, key)
    downloaded = 0
    for name, info in _remote_inventory(CT2_ASSETS[key]).items():
        target = directory / name
        for path in (target, _download_partial_path(target, info)):
            try:
                if path.is_file():
                    downloaded += min(info.size, path.stat().st_size)
                    break
            except OSError:
                continue
    return downloaded or None


def _publish_bundle(stage: Path, destination: Path, asset: CT2Asset) -> None:
    if destination.exists():
        # Keep unrelated files in older local CT2 directories. Publish readiness last.
        (destination / _MANIFEST).unlink(missing_ok=True)
        for name in (*asset.files, _MANIFEST):
            os.replace(stage / name, destination / name)
        with suppress(OSError):
            stage.rmdir()
    else:
        stage.rename(destination)


def _download_bundle(root: Path, key: str, url: str, progress: Progress) -> None:
    from core.setup.setup_models import _download

    asset = CT2_ASSETS[key]
    stage = _download_directory(root, key)
    files = _remote_inventory(asset)
    total = sum(info.size for info in files.values())
    done = 0
    for name, info in files.items():
        # A custom release host must not receive Hugging Face authentication headers.
        _download({}, f"{url}/{name}", info, stage / name, lambda amount: progress(done + amount, total))
        done += info.size
    _publish_bundle(stage, ct2_checkpoint_path(root, key), asset)


def install_ct2_checkpoint(root: Path, key: str, progress: Progress) -> None:
    asset = CT2_ASSETS[key]
    destination = ct2_checkpoint_path(root, key)
    bundle = root / "models" / "live-ct2-assets" / asset.name
    with _INSTALL_LOCK:
        if ct2_checkpoint_ready(root, key):
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent, prefix=f".{asset.name}-") as directory:
            stage = Path(directory) / asset.name
            stage.mkdir()
            if bundle.is_dir():
                files = _bundle_files(bundle, asset)
                total = sum(info["size"] for info in files.values())
                done = 0
                progress(done, total)
                for name, info in files.items():
                    path = stage / name
                    copyfile(bundle / name, path)
                    if path.stat().st_size != info["size"] or _sha256(path) != info["sha256"]:
                        raise RuntimeError(f"Checksum mismatch for {bundle / name}")
                    done += info["size"]
                    progress(done, total)
                (stage / _MANIFEST).write_bytes(_manifest_bytes(asset))
                _publish_bundle(stage, destination, asset)
                return
            progress(0, None)
            if stage_legacy_bundle(root, key, stage):
                _publish_bundle(stage, destination, asset)
                progress(1, 1)
                return
        _download_bundle(root, key, ct2_bundle_url(root, key), progress)
