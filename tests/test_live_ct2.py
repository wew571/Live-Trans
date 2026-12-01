from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def test_flash_uses_cpu_when_cuda_fails_at_first_inference(monkeypatch):
    from core import live_translator

    loaded = []
    calls = []

    class Translator:
        def __init__(self, path, *, device, intra_threads):
            assert path == "portable"
            assert intra_threads == 4
            self.device = device
            loaded.append(device)

        def translate_batch(self, batch, **kwargs):
            calls.append(self.device)
            assert batch == [["Hello", "</s>", "en_XX"]]
            assert kwargs["target_prefix"] == [["vi_VN"]]
            assert kwargs["suppress_sequences"] == [["<pad>"]]
            if self.device == "cuda":
                raise RuntimeError("CUDA initialization failure")
            return [SimpleNamespace(hypotheses=[["vi_VN", "Xin chào"]])]

    monkeypatch.setattr(live_translator, "require_ct2_checkpoint", lambda *_: Path("portable"), raising=False)
    monkeypatch.setattr(live_translator, "_load_cuda_blas", lambda: True)
    monkeypatch.setattr(live_translator, "_load_portable_tokenizer", lambda *_: SimpleNamespace(
        encode=lambda text: [text, "</s>", "en_XX"],
        decode=lambda tokens: tokens[1],
    ), raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(
        Translator=Translator, get_cuda_device_count=lambda: 1,
    ))

    translate = live_translator._load_mbart_translator()
    assert translate(["Hello"]) == ["Xin chào"]
    assert translate(["Hello"]) == ["Xin chào"]
    assert loaded == ["cuda", "cpu"]
    assert calls == ["cuda", "cpu", "cpu"]


def test_bundle_is_validated_and_can_be_moved(tmp_path, monkeypatch):
    from core.live_ct2_assets import (
        CT2_ASSETS, ct2_checkpoint_path, ct2_checkpoint_ready, install_ct2_checkpoint, write_bundle_manifest,
    )

    key = "translate-ja-en"
    asset = replace(CT2_ASSETS[key], sha256s=(sha256(b"fixture data").hexdigest(),) * 6, sizes=(12,) * 6)
    monkeypatch.setitem(CT2_ASSETS, key, asset)
    drop = tmp_path / "models" / "live-ct2-assets" / asset.name
    drop.mkdir(parents=True)
    for name in asset.files:
        (drop / name).write_bytes(b"fixture data")
    write_bundle_manifest(drop, asset)
    manifest = json.loads((drop / "mangalens-source.json").read_bytes())
    assert manifest["revision"] == "539f80eb05306e27a166b45e4264c7fa2eb4de97"
    assert str(tmp_path) not in json.dumps(manifest)

    (drop / "model.bin").write_bytes(b"tamper bytes")
    with pytest.raises(RuntimeError, match="model.bin"):
        install_ct2_checkpoint(tmp_path, key, lambda *_: None)
    assert not ct2_checkpoint_ready(tmp_path, key)

    (drop / "model.bin").write_bytes(b"fixture data")
    install_ct2_checkpoint(tmp_path, key, lambda *_: None)
    installed = ct2_checkpoint_path(tmp_path, key)
    relocated = tmp_path / "relocated"
    target = ct2_checkpoint_path(relocated, key)
    target.parent.mkdir(parents=True)
    installed.rename(target)
    assert ct2_checkpoint_ready(relocated, key)
    (target / "model.bin").write_bytes(b"truncated")
    assert not ct2_checkpoint_ready(relocated, key)


def test_custom_nllb_tokenizer_selects_japanese_and_pads_without_torch(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, pre_tokenizers, processors
    from tokenizers.models import WordLevel

    from core import live_ct2_tokenizers

    vocabulary = {"<unk>": 0, "<pad>": 1, "</s>": 2, "eng_Latn": 3, "jpn_Jpan": 4, "vie_Latn": 5, "one": 6}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens(["<unk>", "<pad>", "</s>", "eng_Latn", "jpn_Jpan", "vie_Latn"])
    backend.post_processor = processors.TemplateProcessing(
        single="eng_Latn $A </s>", special_tokens=[("eng_Latn", 3), ("</s>", 2)],
    )
    path = tmp_path / "tokenizer.json"
    backend.save(str(path))
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "torch", None)

    tokenizer = live_ct2_tokenizers.load_nllb_onnx_tokenizer(path, max_positions=4)
    batch = tokenizer.encode_batch(["one", "one one one"])
    assert [item.ids for item in batch] == [[4, 6, 2, 1], [4, 6, 6, 2]]
    assert [item.attention_mask for item in batch] == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert tokenizer.decode_batch([[5, 6, 2], [5, 6, 6, 2]]) == ["one", "one one"]


def test_remote_bundle_resumes_pinned_files_without_sending_hf_credentials(tmp_path, monkeypatch):
    from core import live_ct2_assets, setup_models
    from core.setup_types import DownloadInterrupted

    key = "live-translate-en-vi"
    asset = live_ct2_assets.CT2_ASSETS[key]
    fixture = b"portable asset bytes"
    checksums = (sha256(fixture).hexdigest(),) * len(asset.files)
    asset = replace(asset, sha256s=checksums, sizes=(len(fixture),) * len(asset.files))
    monkeypatch.setitem(live_ct2_assets.CT2_ASSETS, key, asset)
    monkeypatch.setenv("MANGALENS_CT2_BUNDLE_URL", "https://models.example.test/releases/")
    monkeypatch.setenv("HF_TOKEN", "not-for-this-host")
    source = tmp_path / "source"
    source.mkdir()
    for name in asset.files:
        (source / name).write_bytes(fixture)
    live_ct2_assets.write_bundle_manifest(source, asset)
    resumed = []
    failed_once = False

    def request(env, url, **headers):
        nonlocal failed_once
        assert not env
        prefix = f"https://models.example.test/releases/{asset.name}/"
        assert url.startswith(prefix)
        name = url.removeprefix(prefix)
        data = (source / name).read_bytes()
        offset = 8
        if headers:
            assert name == "model.bin" and headers == {"Range": f"bytes={offset}-"}
            resumed.append(name)
            response = BytesIO(data[offset:])
            response.status = 206
            response.headers = {"Content-Range": f"bytes {offset}-{len(data) - 1}/{len(data)}"}
            return response
        if name == "model.bin" and not failed_once:
            failed_once = True
            data = data[:offset]
        response = BytesIO(data)
        response.status = 200
        return response

    monkeypatch.setattr(setup_models, "_request", request)
    with pytest.raises(DownloadInterrupted):
        live_ct2_assets.install_ct2_checkpoint(tmp_path, key, lambda *_: None)
    assert not live_ct2_assets.ct2_checkpoint_ready(tmp_path, key)
    assert 0 < live_ct2_assets.ct2_downloaded_bytes(tmp_path, key) < live_ct2_assets.ct2_download_size(key)
    live_ct2_assets.install_ct2_checkpoint(tmp_path, key, lambda *_: None)
    assert resumed == ["model.bin"]
    assert live_ct2_assets.ct2_checkpoint_ready(tmp_path, key)
    assert live_ct2_assets.ct2_downloaded_bytes(tmp_path, key) is None


def test_fresh_clone_downloads_flash_bundles_from_pinned_hugging_face_repos(tmp_path, monkeypatch):
    from core.live_ct2_assets import CT2_ASSETS, ct2_bundle_url

    monkeypatch.delenv("MANGALENS_CT2_BUNDLE_URL", raising=False)
    for key, asset in CT2_ASSETS.items():
        assert len(asset.bundle_revision) == 40
        assert ct2_bundle_url(tmp_path, key) == (
            f"https://huggingface.co/{asset.bundle_repository}/resolve/{asset.bundle_revision}"
        )
    monkeypatch.setenv("MANGALENS_CT2_BUNDLE_URL", "https://mirror.example.test/ct2/")
    assert ct2_bundle_url(tmp_path, "translate-ja-en") == "https://mirror.example.test/ct2/mitsua-ja-en"


def test_nllb_ct2_tokenizer_marks_japanese_and_drops_target_language_without_torch(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, pre_tokenizers
    from tokenizers.models import WordLevel

    from core.live_ct2_tokenizers import load_portable_tokenizer

    vocabulary = {"<unk>": 0, "<pad>": 1, "</s>": 2, "eng_Latn": 3, "jpn_Jpan": 4, "one": 5}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.add_special_tokens(["<unk>", "<pad>", "</s>", "eng_Latn", "jpn_Jpan"])
    backend.save(str(tmp_path / "tokenizer.json"))
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "torch", None)

    tokenizer = load_portable_tokenizer(tmp_path, "translate-ja-en-nllb", max_positions=4)
    assert tokenizer.encode("one") == ["jpn_Jpan", "one", "</s>"]
    assert tokenizer.encode("one one one one") == ["jpn_Jpan", "one", "one", "</s>"]
    assert tokenizer.decode(["eng_Latn", "one", "missing", "</s>"]) == "one"
