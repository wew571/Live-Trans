from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import ssl
from threading import Thread
from urllib.error import URLError

import pytest


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch):
    for key in (
        "YOLO_weight", "HF_HOME", "MANGA_LANGUAGE_DETECTION_MODEL", "ZH_READ_MODEL",
        "JA_ELANMT_MODEL", "ZH_TRANS_MODEL", "KR_TRANS_MODEL", "en_vi_weight", "en_vi_token",
        "MANGALENS_LIVE_TRANSLATOR_MODEL", "MANGALENS_LIVE_TRANSLATOR_FACTORY",
        "MANGALENS_LIVE_DET_DIR", "MANGALENS_LIVE_REC_DIR", "HF_HOME", "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "PADDLE_PDX_CACHE_HOME", "HF_TOKEN", "HF_ENDPOINT",
        "XDG_CACHE_HOME", "MANGALENS_OCR_ENGINE",
    ):
        monkeypatch.delenv(key, raising=False)


def _asset(path, content=b"model data"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _items(root):
    from core.setup.setup_models import model_items

    return {item.key: item for item in model_items(root)}


def _mitsua_source_item(root):
    from core.setup import setup_models as setup
    from core.setup.setup_types import InstallationItem

    model = setup._model_specs(root)["translate-ja-en"]
    env = setup.read_setup_environment(root)
    return InstallationItem(model.key, model.label, "model",
                            lambda: setup._ready_path(root, env, model) is not None,
                            lambda progress: setup._install(root, env, model, progress))


def test_default_inventory_and_scan_stay_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")

    items = _items(tmp_path)
    assert items.keys() == {
        "translate-ja-en", "live-translate-en-vi", "live-ocr-det", "live-ocr-rec",
    }
    assert not any(item.is_ready() for item in items.values())
    assert list(tmp_path.iterdir()) == []


def test_startup_lists_addons_separately_from_required_models(tmp_path, monkeypatch):
    from core.setup.setup_models import QwenModelItem, model_items

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    items = model_items(tmp_path, include_optional=True)
    assert {item.key for item in items if item.optional and not isinstance(item, QwenModelItem)} == {
        "translate-ja-en-nllb", "translate-ja-vi-nllb-custom", "live-ocr-medium-det", "live-ocr-medium-rec",
        "live-ocr-tiny-det", "live-ocr-tiny-rec", "live-qwen-runtime", "live-qwen-cuda-runtime",
        "live-qwen-mmproj-2b", "live-qwen-mmproj-4b", "live-qwen-mmproj-9b", "live-qwen-mmproj-27b",
        "live-qwen-dflash-4b", "live-qwen-eagle3-v1-4b", "live-qwen-eagle3-v2-4b",
        "live-qwen-eagle3-v3-4b",
        "live-qwen-eagle3-v4-4b-live-v1-iq4_xs", "live-qwen-eagle3-v4-4b-live-v1-q4_k_m",
        "live-qwen-eagle3-v4-4b-live-v1-q5_k_m", "live-qwen-eagle3-v4-4b-live-v1-q6_k",
        "live-qwen-eagle3-v4-4b-live-v1-q8_0",
        "live-qwen-eagle3-v5-4b-live-v1-iq4_xs", "live-qwen-eagle3-v5-4b-live-v1-q4_k_m",
    }
    assert all(item.optional for item in items if isinstance(item, QwenModelItem))
    assert {item.key for item in items if not item.optional} == {
        "translate-ja-en", "live-translate-en-vi", "live-ocr-det", "live-ocr-rec",
    }


def test_direct_inventory_requires_qwen_and_its_runtime_instead_of_pivot_models(tmp_path):
    from core.settings.ocr_settings import OCRSettings, PRESETS
    from core.setup.setup_models import available_model_settings, model_items

    settings = PRESETS["Ultra"]
    settings.save(tmp_path)
    settings_path = OCRSettings._path(tmp_path)
    legacy = json.loads(settings_path.read_text(encoding="utf-8"))
    settings_path.write_text(json.dumps(legacy | {"qwen_backend": "cuda-python"}), encoding="utf-8")
    direct = {"live-ocr-medium-det", "live-ocr-medium-rec", "live-translate-qwen-ud-q5_k_xl", "live-qwen-runtime"}
    assert {item.key for item in model_items(tmp_path)} == direct
    startup = model_items(tmp_path, include_optional=True)
    assert {item.key for item in startup if not item.optional} == direct
    assert available_model_settings(tmp_path) == settings


def test_qwen_quant_catalog_exposes_supported_files_and_legacy_default(tmp_path):
    from core.setup import setup_models

    quants = setup_models.qwen_quant_options
    assert quants("2b") == ("IQ3_XS", "IQ4_XS", "IQ4_NL", "Q4_K_M", "Q6_K", "Q8_0")
    assert quants("4b") == ("IQ3_XS", "IQ4_XS", "IQ4_NL", "Q4_K_M", "UD-Q5_K_XL", "Q6_K", "Q8_0")
    assert quants("27b") == ("IQ4_XS", "Q4_K_M", "Q6_K", "Q8_0")
    assert quants("4b-live-v1") == ("IQ4_XS", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
    assert setup_models.qwen_model_path(tmp_path, "2b") == tmp_path / "model/Qwen3.5-2B-Q4_K_M.gguf"
    assert setup_models.qwen_model_path(tmp_path, "2b", "IQ3_XS") == tmp_path / "model/Qwen3.5-2B-IQ3_XS.gguf"
    assert setup_models.qwen_model_path(tmp_path, "4b", "UD-Q5_K_XL") == tmp_path / "model/Qwen3.5-4B-UD-Q5_K_XL.gguf"
    assert setup_models.qwen_model_path(tmp_path, "4b-live-v1", "Q4_K_M") == tmp_path / "model/Qwen3.5-4B-Live-Trans-v1-Q4_K_M.gguf"
    assert setup_models.qwen_eagle3_v4_path(tmp_path, "4b-live-v1", "Q6_K") == tmp_path / "model/Qwen3.5-4B-Live-Trans-v1-Eagle3-v4-Q6_K.gguf"
    assert setup_models.qwen_eagle3_v5_path(tmp_path, "4b-live-v1", "IQ4_XS") == tmp_path / "model/Qwen3.5-4B-Live-Trans-v1-Eagle3-v5-IQ4_XS.gguf"
    assert setup_models.qwen_eagle3_v5_path(tmp_path, "4b-live-v1", "Q5_K_M") is None
    assert setup_models.qwen_eagle3_v4_path(tmp_path, "4b", "Q4_K_M") is None
    assert setup_models.qwen_eagle3_v5_path(tmp_path, "4b", "Q4_K_M") is None
    assert setup_models.qwen_eagle3_v3_path(tmp_path, "4b-live-v1") is None
    with pytest.raises(ValueError, match="IQ3_XS"):
        setup_models.qwen_model_path(tmp_path, "27b", "IQ3_XS")


@pytest.mark.parametrize("preset,variant,model_key,projector_file", [
    ("High", "2b", "live-translate-qwen-2b", "mmproj-Qwen3.5-2B-f16.gguf"),
    ("Ultra", "4b", "live-translate-qwen", "mmproj-Qwen3.5-4B-BF16.gguf"),
    ("Extreme", "9b", "live-translate-qwen-9b", "mmproj-F16.gguf"),
    ("Ultimate", "27b", "live-translate-qwen-27b", "mmproj-Qwen3.8-27B-BF16.gguf"),
])
def test_vision_inventory_requires_selected_quant_projector_vulkan_and_detection_only(
    tmp_path, preset, variant, model_key, projector_file,
):
    from dataclasses import replace

    from core.settings.ocr_settings import OCRSettings, PRESETS
    from core.setup.setup_models import model_items, qwen_mmproj_path

    settings = replace(PRESETS[preset], qwen_quant="Q8_0", qwen_vision=True)
    settings.save(tmp_path)
    assert OCRSettings.load(tmp_path) == settings
    projector_key = f"live-qwen-mmproj-{variant}"
    assert qwen_mmproj_path(tmp_path, variant) == tmp_path / "model" / projector_file
    required = {f"{model_key}-q8_0", projector_key, "live-qwen-runtime", "live-ocr-tiny-det"}
    direct = model_items(tmp_path, settings)
    assert {item.key for item in direct} == required
    inventory = {item.key: item for item in model_items(tmp_path, settings, include_optional=True)}
    assert {key for key, item in inventory.items() if not item.optional} == required
    assert {key for key in inventory if key.startswith("live-qwen-mmproj-")} == {
        "live-qwen-mmproj-2b", "live-qwen-mmproj-4b", "live-qwen-mmproj-9b", "live-qwen-mmproj-27b",
    }
    assert inventory[model_key].optional
    assert inventory["live-ocr-medium-det"].optional
    assert inventory["live-ocr-medium-rec"].optional
    assert inventory["live-ocr-rec"].optional
    assert inventory["translate-ja-en-nllb"].optional
    assert inventory["translate-ja-vi-nllb-custom"].optional

    with_script = replace(settings, game_script_enabled=True)
    assert {item.key for item in model_items(tmp_path, with_script)} == required | {"live-ocr-rec"}


@pytest.mark.parametrize("variant,key,filename", [
    ("2b", "live-translate-qwen-2b", "Qwen3.5-2B-Q4_K_M.gguf"),
    ("4b", "live-translate-qwen", "Qwen3.5-4B-Q4_K_M.gguf"),
    ("9b", "live-translate-qwen-9b", "Qwen3.5-9B-Q4_K_M.gguf"),
    ("27b", "live-translate-qwen-27b", "Qwen3.8-27B-Q4_K_M.gguf"),
    ("4b-live-v1", "live-translate-qwen-4b-live-v1", "Qwen3.5-4B-Live-Trans-v1-Q4_K_M.gguf"),
])
def test_direct_inventory_selects_only_requested_qwen_variant(tmp_path, variant, key, filename):
    from dataclasses import replace
    from core.settings.ocr_settings import PRESETS
    from core.setup.setup_models import QwenModelItem, model_items, qwen_model_path

    settings = replace(PRESETS["Ultra"], qwen_model=variant, qwen_quant="Q4_K_M")
    selected = model_items(tmp_path, settings)
    assert {item.key for item in selected if item.key.startswith("live-translate-qwen")} == {key}
    assert not {"translate-ja-en", "live-translate-en-vi"} & {item.key for item in selected}
    all_items = model_items(tmp_path, settings, include_optional=True)
    qwen = {item.key: item for item in all_items if isinstance(item, QwenModelItem)}
    assert {entry.key for entry in qwen.values() if entry.quant == "Q4_K_M"} == {
        "live-translate-qwen", "live-translate-qwen-2b",
        "live-translate-qwen-9b", "live-translate-qwen-27b",
        "live-translate-qwen-4b-live-v1",
    }
    assert len(qwen) == 28
    assert not qwen[key].optional
    assert all(item.optional for other, item in qwen.items() if other != key)
    assert qwen_model_path(tmp_path, variant) == tmp_path / "model" / filename


def test_qwen_runtime_installs_from_verified_zip_and_detects_missing_dll(tmp_path, monkeypatch):
    from zipfile import ZipFile

    from core.setup import setup_models

    archive = setup_models._qwen_runtime_archive(tmp_path)
    archive.parent.mkdir(parents=True)
    with ZipFile(archive, "w") as bundle:
        for name in setup_models._RUNTIME_REQUIRED:
            bundle.writestr(name, b"binary data")
        bundle.writestr("../outside.exe", b"unused and outside the runtime directory")
    monkeypatch.setattr(
        setup_models, "_QWEN_RUNTIME_ASSET",
        setup_models._RemoteFile(archive.stat().st_size, sha256(archive.read_bytes()).hexdigest()),
    )
    inventory = {item.key: item for item in setup_models.model_items(tmp_path, include_optional=True)}
    runtime = inventory["live-qwen-runtime"]
    assert not runtime.is_ready()
    runtime.install(lambda _completed, _total: None)
    assert runtime.is_ready()
    assert not (setup_models.qwen_server_path(tmp_path).parent.parent / "outside.exe").exists()
    setup_models.qwen_server_path(tmp_path).with_name("ggml-vulkan.dll").unlink()
    assert not runtime.is_ready()


def test_qwen_cuda_runtime_installs_both_zips_and_is_required_when_cuda_selected(tmp_path, monkeypatch):
    from dataclasses import replace
    from zipfile import ZipFile

    from core.settings.ocr_settings import PRESETS, QWEN_BACKEND_CUDA
    from core.setup import setup_models

    llama_zip, cudart_zip = setup_models._qwen_cuda_archives(tmp_path)
    llama_zip.parent.mkdir(parents=True)
    llama_files = {
        "llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "llama.dll",
        "ggml-base.dll", "ggml-cuda.dll", "ggml.dll", "mtmd.dll",
    }
    cudart_files = {"cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"}
    with ZipFile(llama_zip, "w") as bundle:
        for name in llama_files:
            bundle.writestr(name, b"cuda binary")
    with ZipFile(cudart_zip, "w") as bundle:
        for name in cudart_files:
            bundle.writestr(name, b"cudart binary")

    monkeypatch.setattr(
        setup_models, "_QWEN_CUDA_ASSET",
        setup_models._RemoteFile(llama_zip.stat().st_size, sha256(llama_zip.read_bytes()).hexdigest()),
    )
    monkeypatch.setattr(
        setup_models, "_QWEN_CUDART_ASSET",
        setup_models._RemoteFile(cudart_zip.stat().st_size, sha256(cudart_zip.read_bytes()).hexdigest()),
    )

    cuda_settings = replace(PRESETS["Ultra"], qwen_backend=QWEN_BACKEND_CUDA)
    required_keys = {item.key for item in setup_models.model_items(tmp_path, cuda_settings)}
    assert setup_models.QWEN_CUDA_RUNTIME_KEY in required_keys
    assert setup_models.QWEN_RUNTIME_KEY not in required_keys

    inventory = {item.key: item for item in setup_models.model_items(tmp_path, cuda_settings, include_optional=True)}
    cuda_item = inventory[setup_models.QWEN_CUDA_RUNTIME_KEY]
    assert not cuda_item.is_ready()
    cuda_item.install(lambda _c, _t: None)
    assert cuda_item.is_ready()
    setup_models.qwen_cuda_server_path(tmp_path).with_name("cudart64_12.dll").unlink()
    assert not cuda_item.is_ready()


def test_missing_saved_addons_fall_back_without_overwriting_saved_selection(tmp_path, monkeypatch):
    from core.settings.ocr_settings import OCRSettings
    from core.setup.setup_models import available_model_settings

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    saved = OCRSettings("medium", "medium", "nllb")
    saved.save(tmp_path)
    installed = tmp_path / "models" / "live-ocr" / "PP-OCRv6_medium_det_onnx"
    for name in ("inference.yml", "inference.onnx"):
        _asset(installed / name, b"{}")
    assert available_model_settings(tmp_path) == OCRSettings("medium", "small", "mitsua")
    assert OCRSettings.load(tmp_path) == saved


def test_startup_scans_saved_combination_and_settings_can_scan_another(tmp_path):
    from core.settings.ocr_settings import OCRSettings
    from core.setup.setup_models import model_items, resolve_model

    settings = OCRSettings("medium", "small")
    settings.save(tmp_path)
    assert OCRSettings.load(tmp_path) == settings
    assert set(_items(tmp_path)) == {
        "translate-ja-en", "live-translate-en-vi", "live-ocr-medium-det", "live-ocr-rec",
    }
    assert resolve_model(tmp_path, "live-ocr-medium-det").endswith("PP-OCRv6_medium_det_onnx")
    assert [item.key for item in model_items(tmp_path, OCRSettings("small", "medium")) if item.key.startswith("live-ocr")] == [
        "live-ocr-det", "live-ocr-medium-rec",
    ]


def test_incomplete_cache_cannot_hide_full_existing_snapshot(tmp_path):
    from core.setup.setup_models import resolve_model

    repository = tmp_path / "model" / "hub" / "models--Mitsua--elan-mt-bt-ja-en"
    snapshot = repository / "snapshots" / ("a" * 40)
    current = repository / "refs" / "main"
    _asset(current, b"b" * 40)
    _asset(repository / "snapshots" / ("b" * 40) / "config.json", b"{}")
    for file in ("config.json", "pytorch_model.bin", "tokenizer_config.json",
                 "source.spm", "target.spm", "vocab.json"):
        _asset(snapshot / file, b"{}" if file.endswith(".json") else b"model data")
    assert _mitsua_source_item(tmp_path).is_ready()
    assert not _items(tmp_path)["translate-ja-en"].is_ready()
    assert resolve_model(tmp_path, "translate-ja-en") == str(snapshot)


def test_medium_requires_custom_onnx_instead_of_japanese_to_english_weights(tmp_path):
    from core.settings.ocr_settings import PRESETS
    from core.setup.setup_models import model_items, resolve_model

    key = "translate-ja-vi-nllb-custom"
    items = {item.key for item in model_items(tmp_path, PRESETS["Medium"])}
    assert items == {key, "live-translate-en-vi", "live-ocr-medium-det", "live-ocr-rec"}
    assert resolve_model(tmp_path, key) == "belumind/nllb-trilingual-en-vi-ja-onnx"


def test_saved_nllb_selection_scans_its_own_checkpoint(tmp_path, monkeypatch):
    from core.translation.live_ct2_assets import ct2_checkpoint_path
    from core.settings.ocr_settings import OCRSettings

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    old_settings = tmp_path / "models" / "live-ocr" / "settings.json"
    _asset(old_settings, b'{"det":"medium","rec":"small"}')
    assert "translate-ja-en" in _items(tmp_path)

    OCRSettings("medium", "small", "nllb").save(tmp_path)
    key = "translate-ja-en-nllb"
    assert set(_items(tmp_path)) == {key, "live-translate-en-vi", "live-ocr-medium-det", "live-ocr-rec"}
    assert ct2_checkpoint_path(tmp_path, key).name == "nllb-ja-en"
    upstream = tmp_path / "models" / "hub" / "models--facebook--nllb-200-distilled-600M" / "snapshots" / ("a" * 40)
    for name in ("config.json", "tokenizer.json", "pytorch_model.bin"):
        _asset(upstream / name, b"{}")
    assert not _items(tmp_path)[key].is_ready()




def test_old_model_settings_do_not_change_fixed_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGALENS_OCR_ENGINE", "transformers")
    from core.setup.setup_models import resolve_model

    (tmp_path / ".env").write_text(
        "JA_ELANMT_MODEL=old/japanese\nMANGALENS_LIVE_TRANSLATOR_MODEL=old/english\n"
        "en_vi_weight=old/en-vi\nen_vi_token=old/tokenizer\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MANGALENS_LIVE_TRANSLATOR_FACTORY", "custom:load")
    monkeypatch.setenv("MANGALENS_LIVE_REC_DIR", str(tmp_path / "old-ocr"))

    assert resolve_model(tmp_path, "translate-ja-en") == "Mitsua/elan-mt-bt-ja-en"
    assert resolve_model(tmp_path, "live-translate-en-vi") == "vinai/vinai-translate-en2vi-v2"
    assert resolve_model(tmp_path, "live-ocr-rec") == str(
        tmp_path / "models" / "live-ocr" / "PP-OCRv6_small_rec_onnx"
    )
    assert set(_items(tmp_path)) == {
        "translate-ja-en", "live-translate-en-vi", "live-ocr-det", "live-ocr-rec",
    }


_WEIGHT_DATA = b"realistic-model-data-for-http-resume"
_REVISION = "a" * 40
_MITSUA_FILES = {
    "config.json": b"{}",
    "pytorch_model.bin": _WEIGHT_DATA,
    "vocab.json": b"{}",
    "source.spm": b"source vocabulary",
    "target.spm": b"target vocabulary",
}


@contextmanager
def _model_server(mode, repo="Mitsua/elan-mt-bt-ja-en", files=None):
    files = files or _MITSUA_FILES
    offsets = []

    class Server(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == f"/api/models/{repo}/revision/main?blobs=true":
                body = json.dumps({
                    "sha": _REVISION,
                    "siblings": [{
                        "rfilename": name,
                        "size": len(data),
                        "lfs": {"sha256": sha256(data).hexdigest()},
                    } for name, data in files.items()],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            prefix = f"/{repo}/resolve/{_REVISION}/"
            name = self.path.removeprefix(prefix)
            if name == self.path or name not in files:
                self.send_error(404)
                return

            if mode != "optional-file" and name != "pytorch_model.bin":
                data = files[name]
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            offset = self.headers.get("Range")
            offsets.append(offset)
            if mode == "optional-file":
                data = files[name]
                body = data[:1] if name == "generation_config.json" else data
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(body)
            elif mode == "corrupt":
                self.send_response(200)
                self.send_header("Content-Length", str(len(_WEIGHT_DATA)))
                self.end_headers()
                self.wfile.write(b"x" * len(_WEIGHT_DATA))
            elif len(offsets) == 1:
                self.send_response(200)
                self.send_header("Content-Length", str(len(_WEIGHT_DATA)))
                self.end_headers()
                self.wfile.write(_WEIGHT_DATA[:12])
            else:
                start = 12 if mode == "resume" else 0
                body = _WEIGHT_DATA[start:]
                self.send_response(206 if start else 200)
                if start:
                    self.send_header("Content-Range", f"bytes {start}-{len(_WEIGHT_DATA) - 1}/{len(_WEIGHT_DATA)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", offsets
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("mode", ["resume", "range-ignored"])
def test_model_download_preserves_a_verified_resume_candidate_and_reports_bytes(tmp_path, monkeypatch, mode):
    from core.setup.setup_types import DownloadInterrupted

    snapshot = tmp_path / "models" / "hub" / "models--Mitsua--elan-mt-bt-ja-en" / "snapshots" / _REVISION
    weight = snapshot / "pytorch_model.bin"
    prefix_bytes = len(_MITSUA_FILES["config.json"])
    with _model_server(mode) as (endpoint, offsets):
        monkeypatch.setenv("HF_ENDPOINT", endpoint)
        item = _mitsua_source_item(tmp_path)
        events = []
        with pytest.raises(DownloadInterrupted):
            item.install(lambda completed, total: events.append((completed, total)))
        assert not item.is_ready()
        assert not weight.exists()
        assert events[-1] == (prefix_bytes + 12, sum(map(len, _MITSUA_FILES.values())))

        retry_progress = []
        item.install(lambda completed, total: retry_progress.append((completed, total)))

    assert offsets == [None, "bytes=12-"]
    assert (prefix_bytes + (12 if mode == "resume" else 0), sum(map(len, _MITSUA_FILES.values()))) in retry_progress
    assert retry_progress[-1] == (sum(map(len, _MITSUA_FILES.values())),) * 2
    assert weight.read_bytes() == _WEIGHT_DATA
    assert item.is_ready()
    assert not list((tmp_path / "models").rglob("*.part"))


def _certificate_error(code, message):
    error = ssl.SSLCertVerificationError(1, message)
    error.verify_code = code
    error.verify_message = message
    return URLError(error)


def test_model_request_retries_missing_issuer_with_verified_public_cas(monkeypatch):
    from core.setup import setup_models

    response = object()
    calls = []

    def open_url(request, timeout, context=None):
        calls.append((request, timeout, context))
        if context is None:
            raise _certificate_error(20, "unable to get local issuer certificate")
        return response

    monkeypatch.setattr(setup_models, "urlopen", open_url)
    result = setup_models._request({}, "https://github.com/model", Range="bytes=32-")

    assert result is response
    assert len(calls) == 2
    first, retry = calls
    assert retry[:2] == first[:2]
    assert retry[0].get_header("Range") == "bytes=32-"
    assert retry[2].check_hostname and retry[2].verify_mode == ssl.CERT_REQUIRED


@pytest.mark.parametrize(("code", "message", "attempts"), [
    (20, "unable to get local issuer certificate", 2),
    (10, "certificate has expired", 1),
    (62, "hostname mismatch", 1),
])
def test_model_request_reports_certificate_failures_without_network_retry(monkeypatch, code, message, attempts):
    from core.setup import setup_models
    from core.setup.setup_types import DownloadInterrupted

    calls = []

    def open_url(request, timeout, context=None):
        calls.append(context)
        raise _certificate_error(code, message)

    monkeypatch.setattr(setup_models, "urlopen", open_url)
    with pytest.raises(RuntimeError, match=f"TLS certificate.*github.com.*{message}") as failure:
        setup_models._request({}, "https://github.com/model")

    assert not isinstance(failure.value, DownloadInterrupted)
    assert len(calls) == attempts


def test_same_size_corrupt_download_is_never_published(tmp_path, monkeypatch):
    with _model_server("corrupt") as (endpoint, _):
        monkeypatch.setenv("HF_ENDPOINT", endpoint)
        item = _mitsua_source_item(tmp_path)
        with pytest.raises(RuntimeError, match="checksum"):
            item.install(lambda _completed, _total: None)
    assert not item.is_ready()
    assert not list((tmp_path / "models").rglob("*.part"))


def test_invalid_endpoint_does_not_expose_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://user:secret@127.0.0.1")
    with pytest.raises(RuntimeError, match="model server address") as error:
        _mitsua_source_item(tmp_path).install(lambda *_: None)
    assert "secret" not in str(error.value)


def test_interruption_during_last_asset_keeps_snapshot_unready(tmp_path, monkeypatch):
    from core.setup.setup_types import DownloadInterrupted

    with _model_server("optional-file", "Mitsua/elan-mt-bt-ja-en", {
        "config.json": b"{}",
        "pytorch_model.bin": b"weight data",
        "vocab.json": b"{}",
        "source.spm": b"source vocabulary",
        "target.spm": b"target vocabulary",
        "generation_config.json": b"{}",
    }) as (endpoint, _):
        monkeypatch.setenv("HF_ENDPOINT", endpoint)
        item = _mitsua_source_item(tmp_path)
        with pytest.raises(DownloadInterrupted):
            item.install(lambda _completed, _total: None)
        assert not item.is_ready()
def test_cache_path_supports_dotenv_default(tmp_path):
    from core.setup.setup_environment import read_setup_environment

    (tmp_path / ".env").write_text(
        'export HF_HOME="${CACHE_DIR:-weights}/hub-cache" # local\n',
        encoding="utf-8-sig",
    )
    assert read_setup_environment(tmp_path)["HF_HOME"] == "weights/hub-cache"


def test_nllb_custom_model_spec_uses_pinned_revision(tmp_path):
    from core.setup.setup_models import NLLB_CUSTOM_MODEL_KEY, _REVISION, _model_specs

    spec = _model_specs(tmp_path)[NLLB_CUSTOM_MODEL_KEY]
    assert spec.revision == "ba0c7ead1b04a9a6f063f03e733fce297308ac54"
    assert _REVISION.fullmatch(spec.revision)


def test_model_request_refuses_hf_token_over_plain_http(monkeypatch):
    from core.setup import setup_models

    calls = []
    response = object()

    def open_url(request, timeout, context=None):
        calls.append(request)
        return response

    monkeypatch.setattr(setup_models, "urlopen", open_url)

    with pytest.raises(RuntimeError, match="HTTPS") as failure:
        setup_models._request({"HF_TOKEN": "hf_secret_token"}, "http://127.0.0.1:8080/model")
    assert "hf_secret_token" not in str(failure.value)
    assert calls == []

    assert setup_models._request({"HF_TOKEN": "hf_secret_token"}, "https://huggingface.co/model") is response
    assert calls[-1].get_header("Authorization") == "Bearer hf_secret_token"

    assert setup_models._request({}, "http://127.0.0.1:8080/model") is response
    assert calls[-1].get_header("Authorization") is None

    assert setup_models._request({"HF_TOKEN": ""}, "http://127.0.0.1:8080/model") is response
    assert calls[-1].get_header("Authorization") is None


def test_nllb_custom_model_ignores_unpinned_cached_snapshot_until_pinned_revision_present(tmp_path, monkeypatch):
    from core.settings.ocr_settings import PRESETS
    from core.setup.setup_models import NLLB_CUSTOM_MODEL_KEY, _cache_repo, _model_specs, model_items, resolve_model

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    spec = _model_specs(tmp_path)[NLLB_CUSTOM_MODEL_KEY]
    repo = _cache_repo(tmp_path / "models" / "hub", spec.source)
    stale_snapshot = repo / "snapshots" / ("0" * 40)
    for name in spec.files.required:
        _asset(stale_snapshot / name, b"{}" if name.endswith(".json") else b"onnx")
    _asset(repo / "refs" / "main", ("0" * 40).encode("ascii"))

    item = {entry.key: entry for entry in model_items(tmp_path, PRESETS["Medium"])}[NLLB_CUSTOM_MODEL_KEY]
    assert not item.is_ready()
    assert resolve_model(tmp_path, NLLB_CUSTOM_MODEL_KEY) == spec.source

    pinned_snapshot = repo / "snapshots" / spec.revision
    for name in spec.files.required:
        _asset(pinned_snapshot / name, b"{}" if name.endswith(".json") else b"onnx")
    assert item.is_ready()
    assert resolve_model(tmp_path, NLLB_CUSTOM_MODEL_KEY) == str(pinned_snapshot)

