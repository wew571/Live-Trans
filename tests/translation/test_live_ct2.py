from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("language", ["mitsua", "vinai"])
def test_ct2_compacts_only_exact_rows_in_one_batch(monkeypatch, language):
    from core.translation import live_translator as lt

    calls = []

    class Model:
        def translate_batch(self, batch, **options):
            calls.append(batch)
            if language == "vinai":
                assert options["target_prefix"] == [["vi_VN"]] * len(batch)
            return [SimpleNamespace(hypotheses=[row]) for row in batch]

    monkeypatch.setattr(lt, "require_ct2_checkpoint", lambda *_: Path("fixture"))
    monkeypatch.setattr(lt, "_load_portable_tokenizer", lambda *_: SimpleNamespace(
        encode=lambda text: [text], decode=lambda row: row[0]))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(
        Translator=lambda *a, **kw: Model(), get_cuda_device_count=lambda: 0))
    translate = lt._load_mitsua_translator() if language == "mitsua" else lt._load_mbart_translator()
    lines = ["Go 3", "Not 3", "Go 3", "Go 4", "Not 3"]
    assert translate(lines) == lines
    assert calls[-1] == [["Go 3"], ["Not 3"], ["Go 4"]]
    assert translate(["Go 3"] * 5) == ["Go 3"] * 5
    assert calls[-1] == [["Go 3"], ["Go 3"]]
    assert translate(["Go 3"]) == ["Go 3"]
    assert calls[-1] == [["Go 3"]]
    assert len(calls) == 3


def test_flash_uses_cpu_when_cuda_fails_at_first_inference(monkeypatch):
    from core.translation import live_translator

    loaded = []
    calls = []

    class Translator:
        def __init__(self, path, *, device, intra_threads, compute_type="default"):
            assert path == "portable"
            assert 2 <= intra_threads <= 6
            assert compute_type == "default"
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
    from core.translation.live_ct2_assets import (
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

    from core.translation import live_ct2_tokenizers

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
    from core.translation import live_ct2_assets
    from core.setup import setup_models
    from core.setup.setup_types import DownloadInterrupted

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
    from core.translation.live_ct2_assets import CT2_ASSETS, ct2_bundle_url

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

    from core.translation.live_ct2_tokenizers import load_portable_tokenizer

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


@pytest.mark.parametrize(("supported_types", "expected_compute_type"), [
    ({"int8", "float32"}, "int8"),
    ({"float32"}, "default"),
])
def test_flash_uses_int8_on_cpu_when_supported(monkeypatch, supported_types, expected_compute_type):
    import os

    from core.translation import live_translator

    init_calls = []

    class Translator:
        def __init__(self, path, **kwargs):
            init_calls.append((path, kwargs))

        def translate_batch(self, batch, **kwargs):
            return [SimpleNamespace(hypotheses=[["vi_VN", "Xin chào"]])]

    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(live_translator, "require_ct2_checkpoint", lambda *_: Path("portable"), raising=False)
    monkeypatch.setattr(live_translator, "_load_portable_tokenizer", lambda *_: SimpleNamespace(
        encode=lambda text: [text, "</s>", "en_XX"],
        decode=lambda tokens: tokens[1],
    ), raising=False)
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(
        Translator=Translator,
        get_cuda_device_count=lambda: 0,
        get_supported_compute_types=lambda device: supported_types if device == "cpu" else set(),
    ))

    translate = live_translator._load_mbart_translator()
    assert translate(["Hello"]) == ["Xin chào"]
    assert init_calls == [("portable", {
        "device": "cpu",
        "compute_type": expected_compute_type,
        "intra_threads": 6,
    })]


def test_vinai_tokenizer_caches_outside_bundle_and_falls_back_on_corrupt_cache(tmp_path, monkeypatch):
    import io

    sentencepiece = pytest.importorskip("sentencepiece", exc_type=ImportError)
    pytest.importorskip("tokenizers", exc_type=ImportError)

    from core.translation.live_ct2_tokenizers import _VinAITokenizer

    checkpoint = tmp_path / "vinai-en-vi"
    checkpoint.mkdir()
    buffer = io.BytesIO()
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(["hello world test one two three", "another sample sentence here"]),
        model_writer=buffer, vocab_size=24, model_type="unigram",
        pad_id=-1, bos_id=0, eos_id=2, unk_id=1, minloglevel=2,
    )
    (checkpoint / "sentencepiece.bpe.model").write_bytes(buffer.getvalue())
    pieces_model = sentencepiece.SentencePieceProcessor(model_file=str(checkpoint / "sentencepiece.bpe.model"))
    pieces = [pieces_model.id_to_piece(index) for index in range(3, pieces_model.vocab_size())]
    vocab = ["<s>", "<pad>", "</s>", "<unk>", *pieces, "en_XX", "vi_VN", "<mask>"]
    (checkpoint / "shared_vocabulary.json").write_text(json.dumps(vocab), encoding="utf-8")
    bundle_files_before = sorted(path.name for path in checkpoint.iterdir())

    tok1 = _VinAITokenizer(checkpoint, max_positions=64)
    assert sorted(path.name for path in checkpoint.iterdir()) == bundle_files_before

    cache_dir = tmp_path / ".tokenizer-cache"
    cache_files = list(cache_dir.glob("vinai-en-vi-*.json"))
    assert len(cache_files) == 1
    encoded = tok1.encode("hello world")
    decoded = tok1.decode(encoded)
    assert encoded[-2:] == ["</s>", "en_XX"]
    assert decoded == "hello world"

    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "sentencepiece", None)
        tok2 = _VinAITokenizer(checkpoint, max_positions=64)
        assert tok2.encode("hello world") == encoded
        assert tok2.decode(encoded) == decoded

    cache_files[0].write_text("{corrupt json", encoding="utf-8")
    tok3 = _VinAITokenizer(checkpoint, max_positions=64)
    assert tok3.encode("hello world") == encoded
    assert tok3.decode(encoded) == decoded
    assert json.loads(cache_files[0].read_text(encoding="utf-8"))

    # Read-only / unwritable cache dir still succeeds silently.
    readonly_parent = tmp_path / "readonly"
    readonly_checkpoint = readonly_parent / "vinai-en-vi"
    readonly_checkpoint.mkdir(parents=True)
    (readonly_checkpoint / "sentencepiece.bpe.model").write_bytes((checkpoint / "sentencepiece.bpe.model").read_bytes())
    (readonly_checkpoint / "shared_vocabulary.json").write_bytes((checkpoint / "shared_vocabulary.json").read_bytes())
    (readonly_parent / ".tokenizer-cache").write_text("unwritable file blocker", encoding="utf-8")
    tok4 = _VinAITokenizer(readonly_checkpoint, max_positions=64)
    assert tok4.encode("hello world") == encoded


def test_load_translator_preload_loads_pivot_models_concurrently(monkeypatch):
    from threading import Barrier

    from core.translation import live_translator

    barrier = Barrier(2, timeout=3)
    calls = []

    def load_ja():
        calls.append("ja")
        barrier.wait()
        return lambda texts: ["hello" for _ in texts]

    def load_en():
        calls.append("en")
        barrier.wait()
        return lambda texts: [f"vi:{text}" for text in texts]

    monkeypatch.setattr(live_translator, "_load_mitsua_translator", load_ja)
    monkeypatch.setattr(live_translator, "_load_mbart_translator", load_en)

    translate = live_translator.load_translator()
    assert calls == []
    translate.preload()
    assert sorted(calls) == ["en", "ja"]

    # Subsequent preload and translate reuse already-loaded translators.
    translate.preload()
    assert translate(["設定", "world"]) == ["vi:hello", "vi:world"]
    assert len(calls) == 2


def test_ct2_cpu_threads_clamp_and_cuda_fallback_keeps_int8(monkeypatch):
    import os

    from core.translation import live_translator

    for reported, expected in [(None, 2), (2, 2), (4, 2), (8, 4), (12, 6), (32, 6)]:
        monkeypatch.setattr(os, "cpu_count", lambda val=reported: val)
        assert live_translator._cpu_threads() == expected

    init_calls = []

    class Translator:
        def __init__(self, path, **kwargs):
            init_calls.append(kwargs)
            self.device = kwargs["device"]

        def translate_batch(self, batch, **kwargs):
            if self.device == "cuda":
                raise RuntimeError("CUDA OOM")
            return [SimpleNamespace(hypotheses=[["vi_VN", "Xin chào"]])]

    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(live_translator, "require_ct2_checkpoint", lambda *_: Path("portable"), raising=False)
    monkeypatch.setattr(live_translator, "_load_cuda_blas", lambda: True)
    monkeypatch.setattr(live_translator, "_load_portable_tokenizer", lambda *_: SimpleNamespace(
        encode=lambda text: [text, "</s>", "en_XX"],
        decode=lambda tokens: tokens[1],
    ), raising=False)
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(
        Translator=Translator,
        get_cuda_device_count=lambda: 1,
        get_supported_compute_types=lambda device: {"int8", "float32"} if device == "cpu" else set(),
    ))

    translate = live_translator._load_mbart_translator()
    assert translate(["Hello"]) == ["Xin chào"]
    assert init_calls == [
        {"device": "cuda", "intra_threads": 6},
        {"device": "cpu", "compute_type": "int8", "intra_threads": 6},
    ]
