from contextlib import nullcontext
import json
import subprocess
import sys
import textwrap
from threading import Thread
import time
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def client_type():
    from core.live_models import LiveModelClient

    return LiveModelClient


@pytest.fixture
def child_modules(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGALENS_LIVE_PYTHON", sys.executable)
    monkeypatch.setenv("LIVE_PYTHONPATH", str(tmp_path))

    def write_module(name, source):
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")

    write_module("ctranslate2", "raise ImportError('CTranslate2 is not installed')")
    return write_module


def test_invalid_or_empty_input_does_not_launch_worker(monkeypatch, client_type):
    monkeypatch.setenv("MANGALENS_LIVE_PYTHON", "missing-inference-executable")
    client = client_type()
    try:
        assert client.translate([]) == []
        with pytest.raises(ValueError, match="BGR"):
            client.ocr(np.zeros((4, 4, 4), dtype=np.uint8))
        with pytest.raises(ValueError, match="BGR"):
            client.ocr(np.zeros((4, 4, 3), dtype=np.float32))
        with pytest.raises(TypeError, match="strings"):
            client.translate([42])
    finally:
        client.close()


def test_live_worker_skips_provider_probes_when_loading_local_weights(monkeypatch):
    from core.live_models import _worker_environment

    flag = "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"
    monkeypatch.delenv(flag, raising=False)
    assert _worker_environment()[flag] == "True"


def test_qwen_preset_round_trips_and_existing_settings_stay_on_the_pivot(tmp_path):
    from core.ocr_settings import OCRSettings, PRESETS

    assert list(PRESETS) == ["Flash", "Medium", "High", "Ultra", "Extreme", "Ultimate"]
    assert {
        name: (preset.det, preset.rec, preset.ja_model, preset.flow, preset.qwen_model)
        for name, preset in PRESETS.items()
    } == {
        "Flash": ("small", "small", "mitsua", "pivot", "4b"),
        "Medium": ("medium", "small", "mitsua", "nllb-vinai", "4b"),
        "High": ("medium", "medium", "mitsua", "direct", "2b"),
        "Ultra": ("medium", "medium", "mitsua", "direct", "4b"),
        "Extreme": ("medium", "medium", "mitsua", "direct", "9b"),
        "Ultimate": ("medium", "medium", "mitsua", "direct", "27b"),
    }
    file = OCRSettings._path(tmp_path)
    file.parent.mkdir(parents=True)
    file.write_text('{"det":"medium","rec":"medium","ja_model":"nllb"}', encoding="utf-8")
    legacy_pivot = OCRSettings.load(tmp_path)
    assert legacy_pivot == OCRSettings("medium", "medium", "nllb")
    assert legacy_pivot.preset is None
    file.write_text('{"det":"medium","rec":"medium","flow":"direct"}', encoding="utf-8")
    assert OCRSettings.load(tmp_path) == PRESETS["Ultra"]
    direct = OCRSettings("medium", "medium", "nllb", "direct", 25000)
    direct.save(tmp_path)
    assert OCRSettings.load(tmp_path) == direct
    assert direct.preset == "Ultra"
    for name, preset in PRESETS.items():
        preset.save(tmp_path)
        assert OCRSettings.load(tmp_path).preset == name
    assert OCRSettings("small", "medium", flow="direct").preset is None
    assert PRESETS["Ultra"].qwen_context == 3000
    for invalid in (999, 25001, True, "3000"):
        with pytest.raises(ValueError):
            OCRSettings(flow="direct", qwen_context=invalid)


def test_medium_batches_japanese_directly_and_uses_vinai_for_english(monkeypatch):
    from core import live_translator

    def japanese(texts):
        assert texts == ["こんにちは", "ありがとう"]
        return ["Xin chao", "Cam on"]

    def english(texts):
        assert texts == ["Hello"]
        return ["Chao"]

    monkeypatch.setattr(live_translator, "_load_custom_nllb_translator", lambda: japanese, raising=False)
    monkeypatch.setattr(live_translator, "_load_mbart_translator", lambda: english)

    translate = live_translator.load_translator(direct_japanese=True)
    assert translate(["こんにちは", "Hello", "123", "ありがとう"]) == ["Xin chao", "Chao", "", "Cam on"]


def test_multi_crop_settings_round_trip_and_preserve_pipeline_defaults(tmp_path):
    from core.ocr_settings import OCRSettings

    configured = OCRSettings(
        crop_count=3, history_turns=50,
        crop_rule_slots=("rule-id", "", ""),
    )
    configured.save(tmp_path)
    assert OCRSettings.load(tmp_path) == configured
    path = OCRSettings._path(tmp_path)
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored.update(crop_count=True, history_turns=51, crop_roles=["speaker", "dialogue", "dialogue"])
    path.write_text(json.dumps(stored), encoding="utf-8")
    restored = OCRSettings.load(tmp_path)
    assert (restored.crop_count, restored.history_turns) == (1, 2)
    assert restored.crop_rule_slots == configured.crop_rule_slots


@pytest.mark.parametrize("previous_backend", ["cuda-python", "vulkan", "unknown"])
def test_saved_backend_is_ignored_and_preserves_qwen_settings(tmp_path, previous_backend):
    from core.ocr_settings import OCRSettings

    configured = OCRSettings(flow="direct", qwen_model="2b", qwen_vision=True, qwen_thinking=True)
    configured.save(tmp_path)
    settings_path = OCRSettings._path(tmp_path)
    stored = json.loads(settings_path.read_text(encoding="utf-8"))
    stored["qwen_backend"] = previous_backend
    settings_path.write_text(json.dumps(stored), encoding="utf-8")
    migrated = OCRSettings.load(tmp_path)
    assert migrated == configured
    migrated.save(tmp_path)
    assert "qwen_backend" not in json.loads(settings_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("variant", ["2b", "4b", "9b", "27b"])
def test_worker_routes_both_languages_directly_to_qwen(monkeypatch, tmp_path, client_type, child_modules, variant):
    from core import live_models
    from core.ocr_settings import OCRSettings
    from core.qwen_rules import save_rule_slot

    child_modules("qwen_worker", f"""
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core"))
        import live_inference_worker
        from core import setup_models

        class FakeQwen:
            def __init__(self, model, server, context_size, *, rules, thinking):
                assert model == Path("test-{variant}.gguf")
                assert server == Path("llama-server.exe")
                assert context_size == 5200
                assert rules == "Giữ tên riêng."
                assert thinking is False

            def __call__(self, texts):
                assert texts == ["設定", "Continue", "一行目\\n二行目"]
                self.last_token_count = 2255
                return ["Cài đặt", "Tiếp tục", "Dòng một và hai"]

            def close(self):
                pass

            def translate_contextual(self, text, *, role, rules, speaker, history):
                assert text == "バラを少しだけ"
                assert role == "dialogue"
                assert rules == "Giọng nhẹ nhàng."
                assert speaker == "Curren Bouquetd'or"
                assert history == [[speaker, f"水やり {{index}}", f"Tưới nước {{index}}."] for index in range(50)]
                self.last_token_count = 245
                return "Cho xin vài bông hồng nhé."

        def unexpected_pivot(*args, **kwargs):
            raise AssertionError("Direct mode called a pivot model")

        live_inference_worker.load_translator = unexpected_pivot
        setup_models.qwen_model_path = lambda root, variant, quant: Path("test-" + variant + ".gguf")
        setup_models.qwen_server_path = lambda root: Path("llama-server.exe")
        sys.modules["core.live_qwen"] = SimpleNamespace(QwenTranslator=FakeQwen)
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "qwen_worker.py")
    rule = save_rule_slot(tmp_path, name="Dialogue", text="Giữ tên riêng.")
    client = client_type(ocr_settings=OCRSettings(
        flow="direct", qwen_context=5200, qwen_rule=rule, qwen_model=variant,
    ))
    try:
        assert client.translate(["設定", "Continue", "一行目\n二行目"]) == [
            "Cài đặt", "Tiếp tục", "Dòng một và hai",
        ]
        assert client.last_token_count == 2255
        history = tuple(("Curren Bouquetd'or", f"水やり {index}", f"Tưới nước {index}.") for index in range(50))
        assert client.translate_contextual(
            "バラを少しだけ", role="dialogue", rules="Giọng nhẹ nhàng.", speaker="Curren Bouquetd'or",
            history=history,
        ) == "Cho xin vài bông hồng nhé."
        assert client.last_token_count == 245
        with pytest.raises(live_models.LiveModelError, match="Invalid live translation context"):
            client.translate_contextual(
                "バラを少しだけ", role="dialogue", rules="Giọng nhẹ nhàng.", speaker="Curren Bouquetd'or",
                history=(*history, history[0]),
            )
    finally:
        client.close()


def test_direct_dialogue_keeps_wrapped_lines_together_without_joining_columns():
    from collections import OrderedDict

    from core.live_translation import LiveTranslationSession, _group_dialogue_lines

    detected = [
        ((220, 12, 340, 32), "Separate column"),
        ((10, 36, 170, 56), "来なかった。"),
        ((10, 12, 150, 32), "彼は"),
        ((10, 140, 170, 160), "別の段落"),
    ]
    grouped = _group_dialogue_lines(detected)
    assert grouped == [
        ((10, 12, 170, 56), "彼は\n来なかった。"),
        ((220, 12, 340, 32), "Separate column"),
        ((10, 140, 170, 160), "別の段落"),
    ]
    requests = []
    cache = OrderedDict()
    models = SimpleNamespace(translate=lambda texts: requests.append(texts) or ["Dịch"] * len(texts))
    lines, _ = LiveTranslationSession._translate(models, grouped, cache, preserve_line_breaks=True)
    assert lines[0].box == (10, 12, 170, 56)
    assert requests == [["彼は\n来なかった。", "Separate column", "別の段落"]]
    assert LiveTranslationSession._translate(models, grouped, cache, preserve_line_breaks=True) == (lines, None)
    assert len(requests) == 1


# Boxes below come from PP-OCRv6 Medium on example/jp screenshots (dialogue crop).
_NAME = ((347, 50, 744, 95), "カレンブーケドール")


def test_dialogue_grouping_joins_a_line_split_at_a_dash():
    from core.live_translation import _group_dialogue_lines

    detected = [
        _NAME,
        ((472, 143, 1034, 181), "（激しく競り合って、勝利を掴む。"),
        ((1206, 183, 1421, 227), "勝負のうち)"),
        ((452, 187, 1133, 225), "隙間に割り込んで、進路を確保するのも"),
    ]
    assert _group_dialogue_lines(detected) == [
        _NAME,
        ((452, 143, 1421, 227), "（激しく競り合って、勝利を掴む。\n隙間に割り込んで、進路を確保するのも\u3000勝負のうち)"),
    ]


def test_dialogue_grouping_joins_overlapping_fragments_on_one_line():
    from core.live_translation import _group_dialogue_lines

    detected = [
        _NAME,
        ((444, 137, 1335, 181), "それからあら。スイートピーが、もう咲いてる。"),
        ((446, 188, 1135, 226), "合わせたら、華やかになるわ。色は"),
        ((1119, 188, 1449, 226), "白が、いいかしら。"),
    ]
    assert [text for _, text in _group_dialogue_lines(detected)] == [
        "カレンブーケドール",
        "それからあら。スイートピーが、もう咲いてる。\n合わせたら、華やかになるわ。色は\u3000白が、いいかしら。",
    ]


def test_dialogue_grouping_reads_split_rows_left_to_right_and_top_to_bottom():
    from core.live_translation import _group_dialogue_lines

    detected = [
        _NAME,
        ((786, 137, 1391, 184), "レースのことも、焦らず悩もうと、"),
        ((466, 143, 786, 181), "はい、大丈夫です。"),
        ((466, 188, 754, 226), "決めましたから。"),
        ((844, 188, 1429, 226), "お気遣い、ありがとうございます。"),
    ]
    assert [text for _, text in _group_dialogue_lines(detected)] == [
        "カレンブーケドール",
        "はい、大丈夫です。\u3000レースのことも、焦らず悩もうと、\n決めましたから。\u3000お気遣い、ありがとうございます。",
    ]


def test_dialogue_grouping_keeps_a_distant_hud_button_apart():
    from core.live_translation import _group_dialogue_lines

    detected = [
        _NAME,
        ((484, 139, 846, 184), "(.…....花束を。勝利を"),
        ((922, 143, 1429, 181), "届けられるのは、ウマ娘だけ。"),
        ((1645, 162, 1723, 196), "Auto"),
        ((536, 188, 1013, 226), "ウマ娘だけが、届けられる)"),
    ]
    assert [text for _, text in _group_dialogue_lines(detected)] == [
        "カレンブーケドール",
        "(.…....花束を。勝利を\u3000届けられるのは、ウマ娘だけ。\nウマ娘だけが、届けられる)",
        "Auto",
    ]


def test_worker_routes_vision_frames_without_loading_ocr(monkeypatch, tmp_path, client_type, child_modules):
    from core import live_models
    from core.ocr_settings import OCRSettings

    child_modules("vision_worker", """
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core"))
        import live_inference_worker
        from core import setup_models

        class FakeVision:
            def __init__(self, model, server, context_size, *, rules, thinking, mmproj_path):
                assert model == Path("test-2b-Q6_K.gguf")
                assert mmproj_path == Path("test-2b-mmproj.gguf")
                assert thinking is True

            def translate_image(self, frame, *, role, rules, speaker, history):
                assert frame.tolist() == [[[10, 20, 30], [40, 50, 60]]]
                assert rules == "Xưng tôi."
                assert speaker == "Curren"
                assert history == [["Curren", "花", "Hoa."]]
                self.last_token_count = 388
                return ("水やり", "Tưới nước.") if role == "dialogue" else ("", "")

            def close(self):
                pass

        def unexpected_loader(*args, **kwargs):
            raise AssertionError("Vision should only load Qwen")

        live_inference_worker._load_ocr = unexpected_loader
        live_inference_worker.load_translator = unexpected_loader
        setup_models.qwen_model_path = lambda root, variant, quant: Path(f"test-{variant}-{quant}.gguf")
        setup_models.qwen_mmproj_path = lambda root, variant: Path(f"test-{variant}-mmproj.gguf")
        setup_models.qwen_server_path = lambda root: Path("llama-server.exe")
        sys.modules["core.live_qwen"] = SimpleNamespace(QwenTranslator=FakeVision)
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "vision_worker.py")
    client = client_type(ocr_settings=OCRSettings(
        flow="direct", qwen_model="2b", qwen_quant="Q6_K", qwen_thinking=True, qwen_vision=True,
    ))
    frame = np.array([[[40, 50, 60], [10, 20, 30]]], dtype=np.uint8)[:, ::-1, :]
    context = {"rules": "Xưng tôi.", "speaker": "Curren", "history": (("Curren", "花", "Hoa."),)}
    try:
        assert client.translate_image(frame, role="dialogue", **context) == ("水やり", "Tưới nước.")
        assert client.last_token_count == 388
        assert client.translate_image(frame, role="speaker", **context) == ("", "")
        assert client.last_token_count == 388
    finally:
        client.close()


@pytest.fixture
def worker_translator(child_modules, tmp_path, monkeypatch):
    from core import live_models

    child_modules("test_worker", """
        from pathlib import Path
        import sys

        sys.path.insert(0, str(Path.cwd() / "core"))
        import live_inference_worker
        from test_translator import build

        live_inference_worker.load_translator = lambda ja_model: build()
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "test_worker.py")
    return lambda source: child_modules("test_translator", source)


def test_worker_transports_unicode_batches_even_if_inference_prints(client_type, worker_translator):
    worker_translator(r"""
        import os

        def build():
            print('loading a custom model', flush=True)
            def translate(texts):
                os.write(1, b"native inference message\n")
                return [f'Bản dịch: {text}' for text in texts]
            return translate
    """)
    client = client_type()
    try:
        assert client.translate(["café\n🧪", "second"]) == ["Bản dịch: café\n🧪", "Bản dịch: second"]
        assert client.translate(["again"]) == ["Bản dịch: again"]
    finally:
        client.close()


def test_live_routes_japanese_lines_and_preserves_mixed_batch_order(monkeypatch):
    from core import live_translator

    loads = []

    def load_japanese():
        loads.append("Mitsua")

        def translate_japanese(texts):
            assert texts == ["設定", "ゲームを開始", "Press E: 扉を開ける"]
            return ["Settings", "Start game", "Press E to open the door"]

        return translate_japanese

    def load_english():
        loads.append("VinAI")

        def translate_english(texts):
            vietnamese = {
                "Steam Library": "Thư viện Steam", "Continue": "Tiếp tục", "Settings": "Cài đặt", "Start game": "Bắt đầu trò chơi",
                "Exit": "Thoát", "Press E to open the door": "Nhấn E để mở cửa",
            }
            return [vietnamese[text] for text in texts]

        return translate_english

    monkeypatch.delenv("MANGALENS_LIVE_TRANSLATOR_FACTORY", raising=False)
    monkeypatch.setattr(live_translator, "_load_mbart_translator", load_english)
    monkeypatch.setattr(live_translator, "_load_mitsua_translator", load_japanese, raising=False)
    monkeypatch.setattr(live_translator, "_load_opus_translator", lambda: pytest.fail("OPUS-MT should not load"), raising=False)
    translate = live_translator.load_translator()

    assert not loads
    assert translate([]) == []
    assert not loads
    assert translate(["Steam Library", "Exit"]) == ["Thư viện Steam", "Thoát"]
    assert loads == ["VinAI"]
    assert translate(["設定", "ｹﾞｰﾑを開始", "Press E: 扉を開ける"]) == [
        "Cài đặt", "Bắt đầu trò chơi", "Nhấn E để mở cửa"
    ]
    assert loads == ["VinAI", "Mitsua"]
    source = ["Continue", "設定", "ｹﾞｰﾑを開始", "Exit", "Press E: 扉を開ける", "한글"]
    expected = ["Tiếp tục", "Cài đặt", "Bắt đầu trò chơi", "Thoát", "Nhấn E để mở cửa", ""]
    assert translate(source) == expected
    assert translate(source) == expected
    assert loads == ["VinAI", "Mitsua"]


@pytest.mark.parametrize("ja_model", [None, "nllb"])
def test_worker_uses_fixed_model_weights_and_tokenizers(monkeypatch, tmp_path, client_type, child_modules, ja_model):
    from core.ocr_settings import OCRSettings

    child_modules("sitecustomize", """
        import os
        from pathlib import Path
        import sys
        from types import SimpleNamespace
        from core import live_translator

        root = Path(os.environ["TEST_CT2_ROOT"])
        live_translator._ROOT = root
        sys.modules["live_translator"] = live_translator

        def checkpoint(actual_root, key):
            assert actual_root == root
            name = live_translator.FLASH_CT2_ASSETS[key].name
            return root / "models" / "live-ct2" / name

        def tokenizer(path, key, max_positions):
            if key == "translate-ja-en":
                assert path.name == "mitsua-ja-en" and max_positions == 512
            else:
                assert key == "live-translate-en-vi"
                assert path.name == "vinai-en-vi" and max_positions == 1024
            return SimpleNamespace(encode=lambda text: [text], decode=lambda tokens: tokens[0])

        live_translator.require_ct2_checkpoint = checkpoint
        live_translator._load_portable_tokenizer = tokenizer
    """)
    child_modules("ctranslate2", """
        from pathlib import Path
        from types import SimpleNamespace

        def get_cuda_device_count():
            return 0

        class Translator:
            def __init__(self, path, *, device, intra_threads):
                assert device == 'cpu' and intra_threads == 4
                self.model = Path(path).name

            def translate_batch(self, batch, *, target_prefix, **kwargs):
                if self.model == 'mitsua-ja-en':
                    assert target_prefix is None
                    assert batch == [['いち'], ['に']]
                    texts = ['one', 'two']
                else:
                    assert self.model == 'vinai-en-vi'
                    assert target_prefix == [['vi_VN']] * len(batch)
                    texts = ['dịch ' + item[0] for item in batch]
                return [SimpleNamespace(hypotheses=[[text]]) for text in texts]
    """)

    if ja_model is None:
        child_modules("torch", "raise AssertionError('Flash imported Torch')")
        child_modules("transformers", "raise AssertionError('Flash imported Transformers')")
    else:
        child_modules("torch", """
            from contextlib import nullcontext

            float32 = 'torch.float32'
            inference_mode = nullcontext

            def set_num_threads(threads):
                assert threads == 4

            class cuda:
                @staticmethod
                def is_available():
                    return False
        """)
        child_modules("transformers", """
            class Inputs(dict):
                def to(self, device):
                    assert device == 'cpu'
                    return self

            class AutoTokenizer:
                unk_token_id = 0

                @classmethod
                def from_pretrained(cls, name, **kwargs):
                    assert 'nllb-200-distilled-600M' in name and kwargs['src_lang'] == 'jpn_Jpan'
                    return cls()

                def convert_tokens_to_ids(self, language):
                    assert language == 'eng_Latn'
                    return 42

                def __call__(self, texts, **kwargs):
                    assert kwargs['padding'] is True and kwargs['max_length'] == 512
                    return Inputs(texts=texts)

                def batch_decode(self, output, skip_special_tokens):
                    assert skip_special_tokens is True
                    return output

            class AutoModelForSeq2SeqLM:
                class config:
                    max_position_embeddings = 1024

                @classmethod
                def from_pretrained(cls, name, **kwargs):
                    assert 'nllb-200-distilled-600M' in name and kwargs['dtype'] == 'torch.float32'
                    return cls()

                def eval(self):
                    return self

                def to(self, device):
                    assert device == 'cpu'
                    return self

                def generate(self, *, texts, num_beams, do_sample, forced_bos_token_id, **kwargs):
                    assert num_beams == 1 and do_sample is False and forced_bos_token_id == 42
                    assert texts == ['いち', 'に']
                    return ['NLLB one', 'NLLB two']
        """)

    monkeypatch.setenv("TEST_CT2_ROOT", str(tmp_path))
    monkeypatch.setenv("MANGALENS_LIVE_TRANSLATOR_FACTORY", "missing:factory")
    monkeypatch.setenv("JA_ELANMT_MODEL", "example/japanese-english")
    monkeypatch.setenv("MANGALENS_LIVE_TRANSLATOR_MODEL", "example/english-vietnamese")
    monkeypatch.setenv("en_vi_weight", "manga/original-weights")
    monkeypatch.setenv("en_vi_token", "manga/original-tokenizer")
    client = client_type(ocr_settings=OCRSettings(ja_model=ja_model)) if ja_model else client_type()
    try:
        assert client.translate(["Ignore"]) == ["dịch Ignore"]
        expected = ["dịch NLLB one", "dịch Ignore", "dịch NLLB two"] if ja_model else [
            "dịch one", "dịch Ignore", "dịch two",
        ]
        assert client.translate(["いち", "Ignore", "に"]) == expected
    finally:
        client.close()


def _ctranslate2_runtime(monkeypatch, tmp_path, *, use_cuda, blas=True):
    from core import live_translator

    calls = SimpleNamespace(conversions=[], translators=[], batches=[], max_lengths=[])

    class Translator:
        def __init__(self, path, **kwargs):
            calls.translators.append((path, kwargs))

        def translate_batch(self, batch, **kwargs):
            calls.batches.append((batch, kwargs))
            return [SimpleNamespace(hypotheses=[["dịch", *tokens]]) for tokens in batch]

    def convert(model_id, tokenizer, output):
        calls.conversions.append((model_id, output))
        (output / "model.bin").write_bytes(b"weights")
        return 1024

    monkeypatch.setattr(live_translator, "_ROOT", tmp_path)
    monkeypatch.setattr(live_translator, "_convert_ctranslate2", convert)
    monkeypatch.setattr(live_translator, "_load_cuda_blas", lambda: blas)
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(Translator=Translator))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: use_cuda), set_num_threads=lambda _: None,
    ))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForSeq2SeqLM=SimpleNamespace(from_pretrained=lambda *_, **__: pytest.fail("Transformers loaded")),
    ))

    class Tokenizer:
        pad_token = "<pad>"

        def __call__(self, text, *, truncation, max_length):
            assert truncation is True
            calls.max_lengths.append(max_length)
            return {"input_ids": text.split()}

        def convert_ids_to_tokens(self, ids):
            return {17: "vi_VN", 42: "eng_Latn"}[ids] if isinstance(ids, int) else list(ids)

        def convert_tokens_to_ids(self, tokens):
            return tokens

        def decode(self, ids, *, skip_special_tokens):
            assert skip_special_tokens is True
            return " ".join(ids)

    return live_translator, Tokenizer(), calls


@pytest.mark.parametrize("use_cuda", [True, False])
@pytest.mark.parametrize(
    ("options", "prefix", "input_limit", "max_length"),
    [
        ({"forced_bos_token_id": 42}, ["eng_Latn"], 512, 512),
        ({"decoder_start_token_id": 17}, ["vi_VN"], None, 1024),
        ({}, None, None, 1024),
    ],
)
def test_live_seq2seq_translates_with_a_cached_ctranslate2_conversion(
    monkeypatch, tmp_path, use_cuda, options, prefix, input_limit, max_length,
):
    live_translator, tokenizer, calls = _ctranslate2_runtime(monkeypatch, tmp_path, use_cuda=use_cuda)

    def load(model_id="example/model"):
        return live_translator._load_batched_seq2seq(
            model_id, tokenizer, ct2_name="example", input_limit=input_limit, **options,
        )

    assert load()(["một hai", "ba"]) == ["dịch một hai", "dịch ba"]
    checkpoint = tmp_path / "models" / "live-ct2" / "example"
    assert [model_id for model_id, _ in calls.conversions] == ["example/model"]
    assert calls.translators == [(str(checkpoint), {"device": "cuda" if use_cuda else "cpu", "intra_threads": 4})]
    batch, decoding = calls.batches[0]
    assert batch == [["một", "hai"], ["ba"]]
    assert decoding == {
        "target_prefix": None if prefix is None else [prefix, prefix], "beam_size": 1,
        "max_decoding_length": 96, "max_batch_size": 32, "suppress_sequences": [["<pad>"]],
    }
    assert calls.max_lengths == [max_length, max_length]

    load()
    assert len(calls.conversions) == 1
    load("example/updated-model")
    assert [model_id for model_id, _ in calls.conversions] == ["example/model", "example/updated-model"]
    assert json.loads((checkpoint / "mangalens-source.json").read_text(encoding="utf-8")) == {
        "model": "example/updated-model", "max_positions": 1024,
    }
    assert sorted(path.name for path in checkpoint.parent.iterdir()) == ["example"]


def test_live_seq2seq_keeps_transformers_without_cuda_12_blas_or_a_working_conversion(monkeypatch, tmp_path):
    live_translator, tokenizer, calls = _ctranslate2_runtime(monkeypatch, tmp_path, use_cuda=True, blas=False)

    assert live_translator._load_ctranslate2("example/model", tokenizer, "example", True, None, {}) is None
    assert not calls.conversions

    def fail(*_):
        raise NotImplementedError("unsupported architecture")

    monkeypatch.setattr(live_translator, "_convert_ctranslate2", fail)
    assert live_translator._load_ctranslate2("example/model", tokenizer, "example", False, None, {}) is None
    assert not calls.translators
    assert not (tmp_path / "models" / "live-ct2" / "example").exists()


@pytest.mark.parametrize("transformers_available", [True, False])
def test_live_seq2seq_falls_back_when_ctranslate2_cannot_open_checkpoint(
    monkeypatch, tmp_path, caplog, transformers_available,
):
    live_translator, _, _ = _ctranslate2_runtime(monkeypatch, tmp_path, use_cuda=True)

    def fail_ctranslate2(*_, **__):
        raise RuntimeError("CTranslate2 cannot open the weights")

    class Inputs(dict):
        def to(self, device):
            assert device == "cuda:0"
            return self

    class Model:
        config = SimpleNamespace(max_position_embeddings=1024)

        def eval(self):
            return self

        def to(self, device):
            assert device == "cuda:0"
            return self

        def generate(self, *, texts, forced_bos_token_id, **kwargs):
            assert forced_bos_token_id == 42
            return [f"dịch {text}" for text in texts]

    def load_transformers(*_, **__):
        if not transformers_available:
            raise RuntimeError("Transformers cannot load the weights")
        return Model()

    monkeypatch.setattr(sys.modules["ctranslate2"], "Translator", fail_ctranslate2)
    monkeypatch.setattr(sys.modules["transformers"].AutoModelForSeq2SeqLM, "from_pretrained", load_transformers)
    monkeypatch.setattr(sys.modules["torch"], "float16", "float16", raising=False)
    monkeypatch.setattr(sys.modules["torch"], "inference_mode", nullcontext, raising=False)

    class Tokenizer:
        def __call__(self, texts, *, max_length, **kwargs):
            assert max_length == 512
            return Inputs(texts=texts)

        def batch_decode(self, outputs, *, skip_special_tokens):
            return outputs

    def load():
        return live_translator._load_batched_seq2seq(
            "example/model", Tokenizer(), ct2_name="example", input_limit=512, forced_bos_token_id=42,
        )

    if transformers_available:
        assert load()(["one"]) == ["dịch one"]
    else:
        with pytest.raises(RuntimeError, match="Transformers cannot load the weights"):
            load()
    assert "CTranslate2 cannot open the weights" in caplog.text


@pytest.mark.parametrize("det,rec", [("small", "small"), ("medium", "small"), ("small", "medium"), ("medium", "medium")])
def test_ocr_sends_noncontiguous_bgr_and_clips_local_boxes(client_type, child_modules, monkeypatch, det, rec):
    from core.ocr_settings import OCRSettings

    monkeypatch.setenv("MANGALENS_OCR_ENGINE", "transformers")
    child_modules("cv2", """
        def setNumThreads(threads):
            assert threads == 4
    """)
    child_modules("torch", """
        def set_num_threads(threads):
            assert threads == 4

        class cuda:
            @staticmethod
            def is_available():
                return False
    """)
    child_modules("paddleocr", """
        class PaddleOCR:
            def __init__(self, **kwargs):
                assert kwargs['device'] == 'cpu'
                assert kwargs['engine'] == 'transformers'
                assert kwargs['engine_config']['dtype'] == 'float32'
                assert kwargs['text_detection_model_name'] == 'PP-OCRv6_DET_SIZE_det'
                assert kwargs['text_recognition_model_name'] == 'PP-OCRv6_REC_SIZE_rec'
                assert kwargs['text_detection_model_dir'].endswith('PP-OCRv6_DET_SIZE_det_safetensors')
                assert kwargs['text_recognition_model_dir'].endswith('PP-OCRv6_REC_SIZE_rec_safetensors')

            def predict(self, frame, **kwargs):
                assert kwargs == {'text_det_limit_side_len': 960, 'text_det_limit_type': 'max'}
                assert frame.shape == (4, 5, 3)
                assert frame[1, 1].tolist() == [19, 23, 29]
                return [{
                    'rec_texts': ['  hello ', '', 'outside'],
                    'rec_polys': [
                        [[-2, 2], [3, -1], [7, 2], [1, 7]],
                        [[1, 1], [3, 1], [3, 3], [1, 3]],
                        [[8, 8], [9, 8], [9, 9], [8, 9]],
                    ],
                }]
    """.replace("DET_SIZE", det).replace("REC_SIZE", rec))
    source = np.zeros((4, 10, 3), dtype=np.uint8)
    source[1, 2] = (19, 23, 29)
    client = client_type(ocr_settings=OCRSettings(det, rec))
    try:
        assert client.ocr(source[:, ::2]) == [((0, 0, 5, 4), "hello")]
    finally:
        client.close()


def test_failed_translation_has_actionable_error_and_reaps_worker(
    monkeypatch, client_type, worker_translator
):
    worker_translator("""
        def build():
            return lambda texts: []
    """)
    processes = []
    popen = subprocess.Popen

    def record_process(*args, **kwargs):
        process = popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", record_process)
    client = client_type()
    try:
        with pytest.raises(RuntimeError, match="one string per input"):
            client.translate(["first"])
        assert len(processes) == 1
        assert processes[0].poll() is not None
        with pytest.raises(RuntimeError, match="closed"):
            client.translate(["second"])
    finally:
        client.close()
        client.close()


def test_worker_timeout_reaps_running_child(client_type, worker_translator):
    worker_translator("""
        import time

        def build():
            def translate(texts):
                time.sleep(10)
                return texts
            return translate
    """)
    client = client_type(request_timeout=0.5)
    try:
        with pytest.raises(RuntimeError, match="timed out"):
            client.translate(["first"])
        with pytest.raises(RuntimeError, match="closed"):
            client.translate(["second"])
    finally:
        client.close()


def test_close_interrupts_started_inference(monkeypatch, client_type, worker_translator, tmp_path):
    ready = tmp_path / "started"
    worker_translator("""
        import os
        from pathlib import Path
        from threading import Event

        def build():
            def translate(texts):
                Path(os.environ['MODEL_TEST_READY']).touch()
                Event().wait()
            return translate
    """)
    monkeypatch.setenv("MODEL_TEST_READY", str(ready))
    errors = []
    client = client_type()

    def translate():
        try:
            client.translate(["first"])
        except RuntimeError as error:
            errors.append(error)

    inference = Thread(target=translate, daemon=True)
    closer = Thread(target=client.close, daemon=True)
    inference.start()
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists(), errors
        assert client.inference_phase == "translating"
    finally:
        closer.start()
        closer.join(5)
        inference.join(5)

    assert not closer.is_alive()
    assert not inference.is_alive()
    assert len(errors) == 1
    assert client.inference_phase is None
    with pytest.raises(RuntimeError, match="closed"):
        client.translate([])
