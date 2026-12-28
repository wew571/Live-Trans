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
    from core.translation.live_models import LiveModelClient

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


def test_preview_shares_loaded_ocr_and_runs_during_translation(monkeypatch, tmp_path, client_type, child_modules):
    from concurrent.futures import ThreadPoolExecutor
    from core.translation import live_models

    child_modules("parallel_worker", """
        import sys
        from pathlib import Path
        from threading import Event
        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker as worker

        recognized = Event()
        model = object()

        def recognize(engine, frame):
            assert engine is model
            if frame[0, 0, 0] == 3:
                raise RuntimeError("transient preview failure")
            if frame[0, 0, 0] == 2:
                recognized.set()
            return [[[0, 0, 2, 2], str(frame[0, 0, 0])]]

        def translate(texts):
            assert recognized.wait(4), "OCR was serialized behind translation"
            return ["translated"]

        worker._load_translation = lambda request, resources: translate
        worker._load_ocr = lambda settings: model
        worker._recognize = recognize
        worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "parallel_worker.py")
    client = client_type(request_timeout=8)
    image = np.ones((2, 2, 3), dtype=np.uint8)
    try:
        assert client.ocr(image) == [((0, 0, 2, 2), "1")]
        with ThreadPoolExecutor(max_workers=1) as executor:
            translation = executor.submit(client.translate, ["one"])
            deadline = time.monotonic() + 3
            while client.inference_phase != "translating" and time.monotonic() < deadline:
                time.sleep(.005)
            assert client.inference_phase == "translating"
            active = client.active_request_id
            failed = client.prefetch_ocr(image * 3)
            assert failed.result(timeout=2) is None
            assert client.active_request_id == active
            preview = client.prefetch_ocr(image * 2)
            assert preview is not None
            assert client.finish_ocr(preview, image * 2) == [((0, 0, 2, 2), "2")]
            assert translation.result(timeout=4) == ["translated"]
        assert client.finish_ocr(failed, image) == [((0, 0, 2, 2), "1")]
    finally:
        client.close()


def test_preview_is_bounded_and_close_wakes_waiter(client_type):
    from queue import Queue

    client = client_type()
    client._write_queue = Queue()
    client._active_request_id = 12
    frame = np.ones((2, 3, 3), dtype=np.uint8)
    first = client.prefetch_ocr(frame)
    assert client.prefetch_ocr(frame) is None
    assert client.active_request_id == 12
    assert client._write_queue.qsize() == 1
    client.close()
    assert first.result(timeout=1) is None


def test_qwen_preset_round_trips_and_existing_settings_stay_on_the_pivot(tmp_path):
    from dataclasses import replace

    from core.settings.ocr_settings import OCRSettings, PRESETS

    assert list(PRESETS) == ["Flash", "Medium", "High", "Ultra", "Extreme", "Ultimate", "Singularity"]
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
        "Singularity": ("medium", "medium", "mitsua", "direct", "4b-live-v1"),
    }
    assert PRESETS["Singularity"].qwen_quant == "Q4_K_M"
    assert PRESETS["Singularity"].qwen_speculative == "eagle3_v5"
    # Singularity invariants: no Vision, no Thinking, v5 only on IQ4_XS/Q4_K_M, no cross-vocab v1..v3/v4..v5 mixing
    with pytest.raises(ValueError):
        OCRSettings(flow="direct", qwen_model="4b-live-v1", qwen_vision=True)
    with pytest.raises(ValueError):
        OCRSettings(flow="direct", qwen_model="4b-live-v1", qwen_thinking=True)
    for bad_sing_spec in ("dflash", "eagle3_v1", "eagle3_v2", "eagle3_v3"):
        with pytest.raises(ValueError):
            OCRSettings(flow="direct", qwen_model="4b-live-v1", qwen_quant="Q4_K_M", qwen_speculative=bad_sing_spec)
    for no_v5_quant in ("Q5_K_M", "Q6_K", "Q8_0"):
        with pytest.raises(ValueError):
            OCRSettings(flow="direct", qwen_model="4b-live-v1", qwen_quant=no_v5_quant, qwen_speculative="eagle3_v5")
        assert OCRSettings(det="medium", rec="medium", flow="direct", qwen_model="4b-live-v1", qwen_quant=no_v5_quant, qwen_speculative="eagle3_v4").preset == "Singularity"
    for std_model in ("2b", "4b", "9b", "27b"):
        for bad_std_spec in ("eagle3_v4", "eagle3_v5"):
            with pytest.raises(ValueError):
                OCRSettings(flow="direct", qwen_model=std_model, qwen_speculative=bad_std_spec)
    file = OCRSettings._path(tmp_path)
    file.parent.mkdir(parents=True)
    file.write_text('{"det":"medium","rec":"medium","ja_model":"nllb"}', encoding="utf-8")
    legacy_pivot = OCRSettings.load(tmp_path)
    assert legacy_pivot == OCRSettings("medium", "medium", "nllb")
    assert legacy_pivot.preset is None
    file.write_text('{"det":"medium","rec":"medium","flow":"direct"}', encoding="utf-8")
    loaded_legacy_direct = OCRSettings.load(tmp_path)
    assert loaded_legacy_direct == replace(PRESETS["Ultra"], qwen_quant="Q4_K_M")
    assert loaded_legacy_direct.preset == "Ultra"
    assert PRESETS["Ultra"].qwen_quant == "UD-Q5_K_XL"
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
    from core.translation import live_translator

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
    from core.settings.ocr_settings import OCRSettings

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


@pytest.mark.parametrize("previous_backend", ["cuda-python", "unknown"])
def test_saved_backend_is_ignored_and_preserves_qwen_settings(tmp_path, previous_backend):
    from core.settings.ocr_settings import OCRSettings

    configured = OCRSettings(flow="direct", qwen_model="2b", qwen_vision=True, qwen_thinking=True)
    configured.save(tmp_path)
    settings_path = OCRSettings._path(tmp_path)
    stored = json.loads(settings_path.read_text(encoding="utf-8"))
    stored["qwen_backend"] = previous_backend
    settings_path.write_text(json.dumps(stored), encoding="utf-8")
    migrated = OCRSettings.load(tmp_path)
    assert migrated == configured
    assert migrated.qwen_backend == "auto"

    for valid_backend in ("auto", "cuda", "vulkan"):
        chosen = OCRSettings(flow="direct", qwen_model="4b", qwen_backend=valid_backend, qwen_speculative=False)
        chosen.save(tmp_path)
        assert OCRSettings.load(tmp_path) == chosen


@pytest.mark.parametrize(("vision", "det", "rec"), [
    (False, "medium", "medium"), (False, "tiny", "tiny"),
    (False, "tiny", "small"), (True, "medium", "medium"),
])
def test_worker_prepares_qwen_before_waiting_for_a_frame(
    monkeypatch, tmp_path, client_type, child_modules, vision, det, rec,
):
    from dataclasses import replace

    from core.translation import live_models
    from core.settings.ocr_settings import PRESETS

    child_modules("prepare_worker", f"""
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker as worker

        events = []

        class Translator:
            def launch(self):
                events.append("qwen launched")

            def __call__(self, texts):
                assert events == ["qwen launched", "ocr loaded", "ocr ran"]
                self.report_phase("translating")
                return ["Cài đặt"]

            def translate_image(self, frame, **context):
                assert events == ["qwen launched"]
                self.report_phase("translating")
                return "設定", "Cài đặt"

        def load_ocr(settings):
            assert events == ["qwen launched"]
            assert (settings.det, settings.rec) == ({det!r}, {rec!r})
            events.append("ocr loaded")
            return sentinel

        def recognize(ocr, frame):
            assert ocr is sentinel
            events.append("ocr ran")
            return [[[0, 0, 2, 2], "設定"]]

        def load_text_detector(size):
            assert events == ["qwen launched"]
            assert size == "tiny"
            return detector_sentinel

        translator = Translator()
        sentinel = object()
        detector_sentinel = object()

        worker._load_translation = lambda request, resources: translator
        worker._load_ocr = load_ocr
        worker._load_text_detector = load_text_detector
        worker._recognize = recognize
        worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "prepare_worker.py")
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    client = client_type(ocr_settings=replace(PRESETS["Ultra"], det=det, rec=rec, qwen_vision=vision))
    try:
        client.prepare()
        assert client.qwen_startup_pending
        if vision:
            assert client.translate_image(frame, role="dialogue", rules="", speaker="", history=()) == (
                "設定", "Cài đặt",
            )
        else:
            assert client.ocr(frame) == [((0, 0, 2, 2), "設定")]
            assert client.translate(["設定"]) == ["Cài đặt"]
        assert not client.qwen_startup_pending
    finally:
        client.close()


def test_prepare_supports_pivot_and_qwen_vision_detector_preload(monkeypatch, tmp_path, client_type, child_modules):
    from core.translation import live_models
    from core.settings.ocr_settings import FLOW_DIRECT, FLOW_NLLB_VINAI, FLOW_PIVOT, OCRSettings

    child_modules("prepare_all_flows_worker", """
        import sys
        from pathlib import Path
        from threading import Barrier

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker as worker

        events = []
        parallel_barrier = Barrier(2, timeout=3)
        ocr_sentinel = object()
        detector_sentinel = object()

        class PivotTranslator:
            def __init__(self, flow):
                self.flow = flow
                self.preloaded = 0

            def preload(self):
                events.append(("preload_start", self.flow))
                parallel_barrier.wait()
                self.preloaded += 1
                events.append(("preload_done", self.flow))

            def __call__(self, texts):
                return [f"{self.flow}:{self.preloaded}:{text}" for text in texts]

        class VisionTranslator:
            def launch(self):
                events.append("qwen_launched")

            def translate_image(self, frame, **context):
                assert "qwen_launched" in events
                assert ("detector_loaded", "tiny") in events
                assert not any(event[0] == "ocr_start" for event in events)
                self.report_phase("translating")
                return "設定", "Cài đặt"

        def load_translation(request, resources):
            flow = request.get("flow", "pivot")
            if flow == "direct":
                return VisionTranslator()
            return PivotTranslator(flow)

        def load_ocr(settings):
            assert not any(event[0] == "ocr_start" for event in events)
            events.append(("ocr_start", settings.det, settings.rec))
            parallel_barrier.wait()
            events.append(("ocr_done", settings.det, settings.rec))
            return ocr_sentinel

        def recognize(ocr, frame):
            assert ocr is ocr_sentinel
            return [[[0, 0, 2, 2], "設定"]]

        def load_text_detector(size):
            assert "qwen_launched" in events
            assert ("detector_loaded", "tiny") not in events
            assert size == "tiny"
            events.append(("detector_loaded", size))
            return detector_sentinel

        def locate_text(detector, frame):
            assert detector is detector_sentinel
            return [[[0, 0, 2, 2], 0.95]]

        class FakeRecognizer:
            def __init__(self, size):
                self.size = size

            def recognize_crops(self, crops):
                return [f"{self.size}:{len(crops)}" for _ in crops]

        def resolve_recognizer_size(preferred):
            assert preferred == "small"
            return preferred

        def load_text_recognizer(size):
            assert size == "small"
            events.append(("recognizer_loaded", size))
            return FakeRecognizer(size)

        worker._load_translation = load_translation
        worker._load_ocr = load_ocr
        worker._recognize = recognize
        worker._load_text_detector = load_text_detector
        worker._locate_text = locate_text
        worker._resolve_recognizer_size = resolve_recognizer_size
        worker._load_text_recognizer = load_text_recognizer
        worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "prepare_all_flows_worker.py")
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    for flow in (FLOW_PIVOT, FLOW_NLLB_VINAI):
        client = client_type(ocr_settings=OCRSettings(det="small", rec="small", flow=flow))
        try:
            client.prepare()
            assert not client.qwen_startup_pending
            assert client.ocr(frame) == [((0, 0, 2, 2), "設定")]
            assert client.translate(["設定"]) == [f"{flow}:1:設定"]
        finally:
            client.close()

    vision_client = client_type(ocr_settings=OCRSettings(
        det="small", rec="small", flow=FLOW_DIRECT, qwen_vision=True,
    ))
    try:
        vision_client.prepare()
        assert vision_client.qwen_startup_pending
        assert vision_client.detect_text(frame) == [((0, 0, 2, 2), 0.95)]
        assert vision_client.translate_image(frame, role="dialogue", rules="", speaker="", history=()) == (
            "設定", "Cài đặt",
        )
        assert not vision_client.qwen_startup_pending
    finally:
        vision_client.close()

    vision_script_client = client_type(ocr_settings=OCRSettings(
        det="medium", rec="medium", flow=FLOW_DIRECT, qwen_vision=True, game_script_enabled=True,
    ))
    try:
        vision_script_client.prepare()
        assert vision_script_client.detect_text(frame) == [((0, 0, 2, 2), 0.95)]
        assert vision_script_client.recognize_boxes(frame, [(0, 0, 2, 2)]) == ["small:1"]
    finally:
        vision_script_client.close()


@pytest.mark.parametrize("variant", ["2b", "4b", "9b", "27b"])
def test_worker_routes_both_languages_directly_to_qwen(monkeypatch, tmp_path, client_type, child_modules, variant):
    from core.translation import live_models
    from core.settings.ocr_settings import OCRSettings
    from core.settings.qwen_rules import save_rule_slot

    child_modules("qwen_worker", f"""
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.setup import setup_models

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

            def translate_contextual(self, text, *, role, rules, speaker, history, glossary=()):
                assert text == "バラを少しだけ"
                assert role == "dialogue"
                assert rules == "Giọng nhẹ nhàng."
                assert speaker == "Curren Bouquetd'or"
                assert history == [[speaker, f"水やり {{index}}", f"Tưới nước {{index}}."] for index in range(50)]
                self.last_token_count = 245
                if glossary:
                    assert glossary == [["バラ", "hoa hồng"]]
                    return "Ưu tiên hoa hồng."
                return "Cho xin vài bông hồng nhé."

        def unexpected_pivot(*args, **kwargs):
            raise AssertionError("Direct mode called a pivot model")

        live_inference_worker.load_translator = unexpected_pivot
        setup_models.qwen_model_path = lambda root, variant, quant: Path("test-" + variant + ".gguf")
        setup_models.qwen_server_path = lambda root: Path("llama-server.exe")
        sys.modules["core.translation.live_qwen"] = SimpleNamespace(QwenTranslator=FakeQwen)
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
        assert client.translate_contextual(
            "バラを少しだけ", role="dialogue", rules="Giọng nhẹ nhàng.", speaker="Curren Bouquetd'or",
            history=history, glossary=(("バラ", "hoa hồng"),),
        ) == "Ưu tiên hoa hồng."
        with pytest.raises(live_models.LiveModelError, match="Invalid live translation context"):
            client.translate_contextual(
                "バラを少しだけ", role="dialogue", rules="Giọng nhẹ nhàng.", speaker="Curren Bouquetd'or",
                history=(*history, history[0]),
            )
    finally:
        client.close()


def test_direct_dialogue_keeps_wrapped_lines_together_without_joining_columns():
    from collections import OrderedDict

    from core.live.live_translation import LiveTranslationSession, _group_dialogue_lines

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
    from core.live.live_translation import _group_dialogue_lines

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
    from core.live.live_translation import _group_dialogue_lines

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
    from core.live.live_translation import _group_dialogue_lines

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
    from core.live.live_translation import _group_dialogue_lines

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


def test_dialogue_grouping_merges_tight_overlapping_short_first_line_and_split_second_line():
    from core.live.live_translation import _group_dialogue_lines

    detected = [
        ((75, 99, 294, 129), "デアリングタクト"),
        ((267, 156, 340, 183), "だって――"),
        ((266, 175, 420, 202), "一緒の風を、"),
        ((430, 175, 592, 213), "感じた方だから。"),
    ]
    assert _group_dialogue_lines(detected) == [
        ((75, 99, 294, 129), "デアリングタクト"),
        ((266, 156, 592, 213), "だって――\n一緒の風を、\u3000感じた方だから。"),
    ]


def test_dialogue_grouping_merges_short_indented_first_line_without_merging_side_column():
    from core.live.live_translation import _group_dialogue_lines

    detected = [
        ((240, 156, 285, 183), "「だって"),
        ((266, 185, 592, 213), "一緒の風を、感じた方だから。」"),
        ((700, 185, 840, 213), "Side column"),
    ]
    assert _group_dialogue_lines(detected) == [
        ((240, 156, 592, 213), "「だって\n一緒の風を、感じた方だから。」"),
        ((700, 185, 840, 213), "Side column"),
    ]
    non_overlapping_columns = [
        ((240, 156, 265, 183), "左"),
        ((270, 185, 420, 213), "右列"),
    ]
    assert _group_dialogue_lines(non_overlapping_columns) == non_overlapping_columns


def test_dialogue_grouping_does_not_merge_vertically_stacked_overlapping_lines_horizontally():
    from core.live.live_translation import _group_dialogue_lines

    stacked_two_lines = [
        ((267, 156, 340, 180), "だって――"),
        ((266, 168, 592, 204), "一緒の風を、感じた方だから。"),
    ]
    assert _group_dialogue_lines(stacked_two_lines) == [
        ((266, 156, 592, 204), "だって――\n一緒の風を、感じた方だから。"),
    ]

    stacked_with_split_second_line = [
        ((280, 156, 355, 183), "だって――"),
        ((266, 169, 420, 207), "一緒の風を、"),
        ((430, 175, 592, 213), "感じた方だから。"),
    ]
    assert _group_dialogue_lines(stacked_with_split_second_line) == [
        ((266, 156, 592, 213), "だって――\n一緒の風を、\u3000感じた方だから。"),
    ]


def test_join_line_fragments_picks_best_vertical_match_over_first_row():
    from core.live.live_translation import (
        _group_dialogue_lines_with_members,
        _join_line_fragments_with_members,
    )

    detected = [
        ((266, 156, 355, 183), "だって――"),
        ((266, 169, 420, 207), "一緒の風を、"),
        ((430, 169, 592, 207), "感じた方だから。"),
    ]
    joined = _join_line_fragments_with_members(detected)
    assert joined == [
        ((266, 156, 355, 183), "だって――", [((266, 156, 355, 183), "だって――")]),
        (
            (266, 169, 592, 207),
            "一緒の風を、\u3000感じた方だから。",
            [((266, 169, 420, 207), "一緒の風を、"), ((430, 169, 592, 207), "感じた方だから。")],
        ),
    ]
    grouped = _group_dialogue_lines_with_members(detected)
    assert grouped == [
        (
            (266, 156, 592, 207),
            "だって――\n一緒の風を、\u3000感じた方だから。",
            [
                ((266, 156, 355, 183), "だって――"),
                ((266, 169, 420, 207), "一緒の風を、"),
                ((430, 169, 592, 207), "感じた方だから。"),
            ],
        ),
    ]

    # Tie-breaker: equal overlap ratio (1.0) prefers the row whose center_y is closest.
    tie_detected = [
        ((10, 100, 100, 130), "tall-offset"),  # h=30, center_y=115
        ((10, 108, 100, 128), "exact-center"), # h=20, center_y=118
        ((110, 108, 200, 128), "right-part"),  # h=20, center_y=118
    ]
    tie_joined = _join_line_fragments_with_members(tie_detected)
    assert [(box, text) for box, text, _ in tie_joined] == [
        ((10, 100, 100, 130), "tall-offset"),
        ((10, 108, 200, 128), "exact-center\u3000right-part"),
    ]

    # Taller-row saturation: vert_iou (19/21 vs 20/30) picks aligned Row 1 instead of taller Row 0.
    tall_sat_detected = [
        ((10, 100, 100, 130), "tall-row"),
        ((10, 110, 100, 130), "aligned-row"),
        ((110, 109, 200, 129), "fragment"),
    ]
    tall_sat_joined = _join_line_fragments_with_members(tall_sat_detected)
    assert [(box, text) for box, text, _ in tall_sat_joined] == [
        ((10, 100, 100, 130), "tall-row"),
        ((10, 109, 200, 130), "aligned-row\u3000fragment"),
    ]

    # Symmetric vertical straddle: equal vert_iou and |center_y diff| tie-breaks by smaller horizontal gap.
    straddle_detected = [
        ((100, 100, 210, 120), "far-row"),
        ((100, 110, 255, 130), "near-row"),
        ((260, 105, 320, 125), "fragment"),
    ]
    straddle_joined = _join_line_fragments_with_members(straddle_detected)
    assert [(box, text) for box, text, _ in straddle_joined] == [
        ((100, 100, 210, 120), "far-row"),
        ((100, 105, 320, 130), "near-row\u3000fragment"),
    ]


def test_worker_routes_vision_frames_without_loading_ocr(monkeypatch, tmp_path, client_type, child_modules):
    from core.translation import live_models
    from core.settings.ocr_settings import OCRSettings

    child_modules("vision_worker", """
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.setup import setup_models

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
        sys.modules["core.translation.live_qwen"] = SimpleNamespace(QwenTranslator=FakeVision)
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
    from core.translation import live_models

    child_modules("test_worker", """
        from pathlib import Path
        import sys

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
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
    from core.translation import live_translator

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
    from core.settings.ocr_settings import OCRSettings
    from core.translation import live_models

    child_modules("fixed_models_worker", """
        import os
        from pathlib import Path
        import sys
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.translation import live_translator

        root = Path(os.environ["TEST_CT2_ROOT"])
        live_translator._ROOT = root
        sys.modules["live_translator"] = live_translator

        def checkpoint(actual_root, key):
            assert actual_root == root
            name = live_translator.CT2_ASSETS[key].name
            return root / "models" / "live-ct2" / name

        def tokenizer(path, key, max_positions):
            if key == "translate-ja-en":
                assert path.name == "mitsua-ja-en" and max_positions == 512
            elif key == "translate-ja-en-nllb":
                assert path.name == "nllb-ja-en" and max_positions == 512
            else:
                assert key == "live-translate-en-vi"
                assert path.name == "vinai-en-vi" and max_positions == 1024
            return SimpleNamespace(encode=lambda text: [text], decode=lambda tokens: tokens[0])

        live_translator.require_ct2_checkpoint = checkpoint
        live_translator._load_portable_tokenizer = tokenizer
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "fixed_models_worker.py")
    child_modules("ctranslate2", """
        from pathlib import Path
        from types import SimpleNamespace

        def get_cuda_device_count():
            return 0

        class Translator:
            def __init__(self, path, *, device, intra_threads, compute_type="default"):
                import os

                assert device == 'cpu'
                assert intra_threads == max(2, min(6, (os.cpu_count() or 4) // 2))
                assert compute_type == 'default'
                self.model = Path(path).name

            def translate_batch(self, batch, *, target_prefix, **kwargs):
                if self.model == 'mitsua-ja-en':
                    assert target_prefix is None
                    assert batch == [['いち'], ['に']]
                    texts = ['one', 'two']
                elif self.model == 'nllb-ja-en':
                    assert target_prefix == [['eng_Latn']] * 2
                    assert batch == [['いち'], ['に']]
                    texts = ['NLLB one', 'NLLB two']
                else:
                    assert self.model == 'vinai-en-vi'
                    assert target_prefix == [['vi_VN']] * len(batch)
                    texts = ['dịch ' + item[0] for item in batch]
                return [SimpleNamespace(hypotheses=[[text]]) for text in texts]
    """)

    child_modules("torch", "raise AssertionError('CTranslate2 translation imported Torch')")
    child_modules("transformers", "raise AssertionError('CTranslate2 translation imported Transformers')")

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


@pytest.mark.parametrize("det,rec", [("small", "small"), ("medium", "small"), ("small", "medium"), ("medium", "medium")])
def test_ocr_sends_noncontiguous_bgr_and_clips_local_boxes(client_type, child_modules, monkeypatch, tmp_path, det, rec):
    from core.settings.ocr_settings import OCRSettings, ocr_model_key
    from core.translation import live_models

    monkeypatch.setenv("MANGALENS_OCR_ENGINE", "transformers")
    child_modules("torch", "raise AssertionError('ONNX OCR imported torch')")
    child_modules("paddleocr", "raise AssertionError('ONNX OCR imported PaddleOCR')")
    child_modules("ocr_worker", """
        from pathlib import Path
        import sys
        from types import ModuleType

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.setup import setup_models

        def resolve_model(root, key):
            folder = Path(__file__).parent / key
            folder.mkdir(exist_ok=True)
            for name in ('inference.onnx', 'inference.yml'):
                (folder / name).touch()
            return str(folder)

        class OnnxOCR:
            def __init__(self, det_path, rec_path):
                assert det_path.name == 'DET_KEY'
                assert rec_path.name == 'REC_KEY'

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

        setup_models.resolve_model = resolve_model
        live_inference_worker.resolve_model = resolve_model
        module = ModuleType('core.ocr.live_ocr_onnx')
        module.OnnxOCR = OnnxOCR
        sys.modules[module.__name__] = module
        live_inference_worker.main()
    """.replace("DET_KEY", ocr_model_key("det", det)).replace("REC_KEY", ocr_model_key("rec", rec)))
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "ocr_worker.py")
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


def test_worker_exit_is_classified_as_a_disconnect(client_type, worker_translator):
    from core.translation import live_models

    worker_translator("""
        import os

        def build():
            return lambda texts: os._exit(1)
    """)
    worker = client_type()
    try:
        with pytest.raises(live_models.LiveWorkerDisconnected, match="worker exited"):
            worker.translate(["first"])
    finally:
        worker.close()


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


@pytest.mark.parametrize("vision", [False, True])
def test_recoverable_worker_error_keeps_worker_alive_for_next_request(
    monkeypatch, tmp_path, client_type, child_modules, vision,
):
    from core.translation import live_models
    from core.settings.ocr_settings import OCRSettings

    child_modules("recoverable_worker", """
        import os
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.setup import setup_models
        from core.translation.live_qwen import QwenOutputError

        class FakeQwen:
            def __init__(self, model, server, context_size, *, rules, thinking, mmproj_path=None):
                self.calls = 0

            def translate_contextual(self, text, *, role, rules, speaker, history, glossary=()):
                self.calls += 1
                if self.calls == 1:
                    raise QwenOutputError("Malformed JSON output")
                return f"ok:{os.getpid()}:{text}"

            def translate_image(self, frame, *, role, rules, speaker, history):
                self.calls += 1
                if self.calls == 1:
                    raise QwenOutputError("Malformed Vision output")
                return "原文", f"ok:{os.getpid()}"

            def close(self):
                pass

        setup_models.qwen_model_path = lambda root, variant, quant: Path("test.gguf")
        setup_models.qwen_mmproj_path = lambda root, variant: Path("mmproj.gguf")
        setup_models.qwen_server_path = lambda root: Path("llama-server.exe")
        sys.modules["core.translation.live_qwen"] = SimpleNamespace(QwenTranslator=FakeQwen, QwenOutputError=QwenOutputError)
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "recoverable_worker.py")

    processes = []
    real_popen = subprocess.Popen

    def record_popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", record_popen)
    client = client_type(ocr_settings=OCRSettings(flow="direct", qwen_vision=vision))
    try:
        if vision:
            frame = np.zeros((2, 2, 3), dtype=np.uint8)
            with pytest.raises(live_models.RecoverableLiveModelError, match="Malformed Vision output"):
                client.translate_image(frame, role="dialogue", rules="", speaker="", history=())
            assert len(processes) == 1
            assert processes[0].poll() is None

            assert client.translate_image(frame, role="dialogue", rules="", speaker="", history=()) == (
                "原文", f"ok:{processes[0].pid}",
            )
            assert len(processes) == 1
            assert processes[0].poll() is None
        else:
            with pytest.raises(live_models.RecoverableLiveModelError, match="Malformed JSON output"):
                client.translate_contextual("一行目", role="dialogue", rules="", speaker="", history=())
            assert len(processes) == 1
            assert processes[0].poll() is None

            second = client.translate_contextual("二行目", role="dialogue", rules="", speaker="", history=())
            assert second == f"ok:{processes[0].pid}:二行目"
            assert len(processes) == 1
            assert processes[0].poll() is None
    finally:
        client.close()


def test_worker_streams_partials_throttled_and_vision_source(monkeypatch, tmp_path, client_type, child_modules):
    from core.translation import live_models
    from core.settings.ocr_settings import OCRSettings

    child_modules("streaming_worker", """
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.setup import setup_models

        clock = [100.0]
        live_inference_worker.monotonic = lambda: clock[0]

        class FakeQwen:
            def __init__(self, model, server, context_size, *, rules, thinking, mmproj_path=None):
                pass

            def translate_contextual(
                self, text, *, role, rules, speaker, history, glossary=(), on_delta=None, cancel_event=None,
            ):
                assert on_delta is not None
                assert cancel_event is not None and not cancel_event.is_set()
                on_delta("")
                on_delta("X")
                clock[0] += 0.02
                on_delta("Xa")
                clock[0] += 0.05
                on_delta("X")
                on_delta("Xab")
                clock[0] += 0.10
                on_delta("Xab")
                on_delta("Xabc")
                self.last_token_count = 123
                return "Xabc"

            def translate_image(
                self, frame, *, role, rules, speaker, history, on_delta=None, on_source=None, cancel_event=None,
            ):
                assert on_delta is not None
                assert on_source is not None
                assert cancel_event is not None and not cancel_event.is_set()
                on_source("設定")
                on_source("設定-ignored")
                on_delta("Cài")
                clock[0] += 0.03
                on_delta("Cài đ")
                clock[0] += 0.07
                on_delta("Cài đặt")
                self.last_token_count = 321
                return "設定", "Cài đặt"

            def close(self):
                pass

        setup_models.qwen_model_path = lambda root, variant, quant: Path("test.gguf")
        setup_models.qwen_mmproj_path = lambda root, variant: Path("mmproj.gguf")
        setup_models.qwen_server_path = lambda root: Path("llama-server.exe")
        sys.modules["core.translation.live_qwen"] = SimpleNamespace(QwenTranslator=FakeQwen)
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "streaming_worker.py")

    client = client_type(ocr_settings=OCRSettings(flow="direct"))
    assert client.supports_streaming is True
    try:
        partials = []
        result = client.translate_contextual(
            "テスト", role="dialogue", rules="", speaker="", history=(), on_partial=partials.append,
        )
        assert result == "Xabc"
        assert partials == ["X", "Xab", "Xabc"]
        assert client.last_token_count == 123
    finally:
        client.close()

    vision_client = client_type(ocr_settings=OCRSettings(flow="direct", qwen_model="2b", qwen_vision=True))
    try:
        vision_partials = []
        vision_sources = []
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        result = vision_client.translate_image(
            frame, role="dialogue", rules="", speaker="", history=(),
            on_partial=vision_partials.append, on_vision_source=vision_sources.append,
        )
        assert result == ("設定", "Cài đặt")
        assert vision_sources == ["設定"]
        assert vision_partials == ["Cài", "Cài đặt"]
        assert vision_client.last_token_count == 321
    finally:
        vision_client.close()


def test_worker_cancel_aborts_active_request_and_keeps_worker_warm(monkeypatch, tmp_path, client_type, child_modules):
    from core.translation import live_models
    from core.settings.ocr_settings import OCRSettings

    child_modules("cancel_worker", """
        import os
        import sys
        from pathlib import Path
        from threading import Event
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.setup import setup_models
        from core.translation.live_qwen import QwenCancelledError

        class FakeQwen:
            init_count = 0

            def __init__(self, model, server, context_size, *, rules, thinking, mmproj_path=None):
                FakeQwen.init_count += 1
                self.cancel_calls = 0
                self.cancel_hook = Event()

            def cancel(self):
                self.cancel_calls += 1
                self.cancel_hook.set()

            def translate_contextual(
                self, text, *, role, rules, speaker, history, glossary=(), on_delta=None, cancel_event=None,
            ):
                if text == "slow":
                    if on_delta is not None:
                        on_delta("partial-1")
                    assert self.cancel_hook.wait(5)
                    assert cancel_event is not None and cancel_event.is_set()
                    raise QwenCancelledError("aborted")
                return f"warm:{os.getpid()}:{FakeQwen.init_count}:{self.cancel_calls}:{text}"

            def translate_image(
                self, frame, *, role, rules, speaker, history, on_delta=None, on_source=None, cancel_event=None,
            ):
                if frame[0, 0, 0] == 1:
                    if on_source is not None:
                        on_source("SCRIPT_HIT")
                    assert cancel_event is not None and cancel_event.wait(5)
                    raise QwenCancelledError("aborted vision")
                return "SRC", f"warm-vision:{os.getpid()}:{FakeQwen.init_count}"

            def close(self):
                pass

        setup_models.qwen_model_path = lambda root, variant, quant: Path("test.gguf")
        setup_models.qwen_mmproj_path = lambda root, variant: Path("mmproj.gguf")
        setup_models.qwen_server_path = lambda root: Path("llama-server.exe")
        sys.modules["core.translation.live_qwen"] = SimpleNamespace(
            QwenTranslator=FakeQwen, QwenCancelledError=QwenCancelledError,
        )
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "cancel_worker.py")

    processes = []
    real_popen = subprocess.Popen

    def record_popen(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", record_popen)
    client = client_type(ocr_settings=OCRSettings(flow="direct"))
    try:
        got_partial = []

        def on_partial(text):
            got_partial.append(text)
            client.cancel()

        with pytest.raises(live_models.LiveRequestCancelled):
            client.translate_contextual("slow", role="dialogue", rules="", speaker="", history=(), on_partial=on_partial)
        assert got_partial == ["partial-1"]
        assert len(processes) == 1
        assert processes[0].poll() is None

        follow_up = client.translate_contextual("next", role="dialogue", rules="", speaker="", history=())
        assert follow_up == f"warm:{processes[0].pid}:1:1:next"
        assert len(processes) == 1
        assert processes[0].poll() is None
    finally:
        client.close()

    processes.clear()
    vision_client = client_type(ocr_settings=OCRSettings(flow="direct", qwen_model="2b", qwen_vision=True))
    try:
        sources = []

        def on_source(src):
            sources.append(src)
            vision_client.cancel()

        first_frame = np.ones((2, 2, 3), dtype=np.uint8)
        with pytest.raises(live_models.LiveRequestCancelled):
            vision_client.translate_image(
                first_frame, role="dialogue", rules="", speaker="", history=(), on_vision_source=on_source,
            )
        assert sources == ["SCRIPT_HIT"]
        assert len(processes) == 1
        assert processes[0].poll() is None

        second_frame = np.zeros((2, 2, 3), dtype=np.uint8)
        assert vision_client.translate_image(
            second_frame, role="dialogue", rules="", speaker="", history=(),
        ) == ("SRC", f"warm-vision:{processes[0].pid}:1")
        assert len(processes) == 1
    finally:
        vision_client.close()


def test_worker_stale_cancel_for_previous_request_does_not_cancel_next_request(
    monkeypatch, tmp_path, client_type, child_modules,
):
    from core.translation import live_models
    from core.settings.ocr_settings import OCRSettings

    child_modules("stale_cancel_worker", """
        import sys
        import time
        from pathlib import Path
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.setup import setup_models

        class FakeQwen:
            def __init__(self, model, server, context_size, *, rules, thinking):
                self.cancel_calls = 0

            def cancel(self):
                self.cancel_calls += 1

            def translate_contextual(
                self, text, *, role, rules, speaker, history, glossary=(), on_delta=None, cancel_event=None,
            ):
                if text == "req-2" and on_delta is not None:
                    on_delta("started-2")
                    time.sleep(0.12)
                assert cancel_event is not None and not cancel_event.is_set()
                return f"{text}:{self.cancel_calls}"

            def close(self):
                pass

        setup_models.qwen_model_path = lambda root, variant, quant: Path("test.gguf")
        setup_models.qwen_server_path = lambda root: Path("llama-server.exe")
        sys.modules["core.translation.live_qwen"] = SimpleNamespace(QwenTranslator=FakeQwen)
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "stale_cancel_worker.py")

    client = client_type(ocr_settings=OCRSettings(flow="direct"))
    try:
        assert client.translate_contextual("req-1", role="dialogue", rules="", speaker="", history=()) == "req-1:0"

        # Inject a stale cancel for request_id=1 before Request 2 starts, AND another while Request 2 is active.
        with client._write_lock:
            live_models.write_packet(client._process.stdin, {"op": "cancel", "request_id": 1})

        def on_partial(text):
            if text == "started-2":
                with client._write_lock:
                    live_models.write_packet(client._process.stdin, {"op": "cancel", "request_id": 1})

        result = client.translate_contextual(
            "req-2", role="dialogue", rules="", speaker="", history=(), on_partial=on_partial,
        )
        assert result == "req-2:0"
    finally:
        client.close()


def test_worker_recognize_boxes_returns_texts_or_none_when_rec_missing(
    monkeypatch, tmp_path, client_type, child_modules,
):
    from core.translation import live_models
    from core.settings.ocr_settings import FLOW_DIRECT, OCRSettings

    child_modules("recognize_boxes_worker", """
        import os
        import sys
        from pathlib import Path
        from types import ModuleType, SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.setup import setup_models

        events = []

        def available_sizes():
            return set(os.environ.get("TEST_AVAILABLE_REC", "").split(",")) - {""}

        def resolve_model(root, key):
            folder = Path(os.environ["TEST_MODEL_DIR"]) / key
            folder.mkdir(parents=True, exist_ok=True)
            if key == "live-ocr-tiny-det":
                for name in ("inference.onnx", "inference.yml"):
                    (folder / name).touch()
            for size in available_sizes():
                if key == f"live-ocr-{size}-rec" or (size == "small" and key == "live-ocr-rec"):
                    for name in ("inference.onnx", "inference.yml"):
                        (folder / name).touch()
            return str(folder)

        class FakeDetector:
            def __init__(self, directory):
                events.append(("det_init", directory.name))

        class FakeRecognizer:
            init_count = 0

            def __init__(self, directory):
                FakeRecognizer.init_count += 1
                self.dir_name = directory.name
                events.append(("rec_init", directory.name))

            def recognize_crops(self, crops):
                events.append(("rec_crops", self.dir_name, [tuple(crop.shape) for crop in crops]))
                return [
                    f"{self.dir_name}:{FakeRecognizer.init_count}:{crop.shape[0]}x{crop.shape[1]}"
                    for crop in crops
                ]

        class FakeVision:
            def __init__(self, model, server, context_size, *, rules, thinking, mmproj_path=None):
                pass

            def launch(self):
                events.append(("qwen_launch",))

            def translate_image(self, frame, **context):
                if os.environ.get("TEST_EXPECT_PRELOAD_REC") == "1":
                    assert ("rec_init", "live-ocr-rec") in events
                else:
                    assert not any(ev[0] == "rec_init" for ev in events)
                return "src", "trans"

            def close(self):
                pass

        live_inference_worker.resolve_model = resolve_model
        setup_models.qwen_model_path = lambda root, variant, quant: Path("test.gguf")
        setup_models.qwen_mmproj_path = lambda root, variant: Path("mmproj.gguf")
        setup_models.qwen_server_path = lambda root: Path("llama-server.exe")
        sys.modules["core.translation.live_qwen"] = SimpleNamespace(QwenTranslator=FakeVision)
        ocr_mod = ModuleType("core.ocr.live_ocr_onnx")
        ocr_mod.OnnxTextDetector = FakeDetector
        ocr_mod.OnnxTextRecognizer = FakeRecognizer
        sys.modules["core.ocr.live_ocr_onnx"] = ocr_mod
        live_inference_worker._load_text_detector = lambda size: FakeDetector(live_inference_worker._onnx_ocr_path("det", size))
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "recognize_boxes_worker.py")

    frame = np.zeros((120, 120, 3), dtype=np.uint8)

    # 1. Medium requested, only small installed -> prepare(preload_rec=True) falls back to small and warms it;
    #    vertical box (w=30, h=90 -> h >= 1.5*w) rotates to (30, 90, 3) before recognize_crops.
    monkeypatch.setenv("TEST_MODEL_DIR", str(tmp_path / "models_small"))
    monkeypatch.setenv("TEST_AVAILABLE_REC", "small")
    monkeypatch.setenv("TEST_EXPECT_PRELOAD_REC", "1")
    client = client_type(ocr_settings=OCRSettings(
        det="medium", rec="medium", flow=FLOW_DIRECT, qwen_model="2b",
        qwen_vision=True, game_script_enabled=True,
    ))
    try:
        assert client.recognize_boxes(frame, []) == []
        assert client.recognition_cache_scope() is None
        client.prepare()
        scope = client.recognition_cache_scope()
        assert scope is not None
        assert client.ocr_worker_scope() is scope[0]
        # translate_image asserts ("rec_init", "live-ocr-rec") already happened during prepare!
        assert client.translate_image(frame, role="dialogue", rules="", speaker="", history=()) == ("src", "trans")
        texts = client.recognize_boxes(frame, [(10, 10, 70, 30), (20, 10, 50, 100)])
        assert texts == ["live-ocr-rec:1:20x60", "live-ocr-rec:1:30x90"]
        assert client.recognition_cache_scope() == scope
    finally:
        client.close()
    assert client.recognition_cache_scope() is None
    assert client.ocr_worker_scope() is None

    # 2. game_script_enabled=False -> prepare does NOT preload rec.
    monkeypatch.setenv("TEST_MODEL_DIR", str(tmp_path / "models_no_preload"))
    monkeypatch.setenv("TEST_AVAILABLE_REC", "small")
    monkeypatch.setenv("TEST_EXPECT_PRELOAD_REC", "0")
    no_script_client = client_type(ocr_settings=OCRSettings(
        det="medium", rec="medium", flow=FLOW_DIRECT, qwen_model="2b",
        qwen_vision=True, game_script_enabled=False,
    ))
    try:
        no_script_client.prepare()
        assert no_script_client.translate_image(frame, role="dialogue", rules="", speaker="", history=()) == (
            "src", "trans",
        )
    finally:
        no_script_client.close()

    # 3. No Rec models installed -> prepare succeeds and recognize_boxes returns None cleanly.
    monkeypatch.setenv("TEST_MODEL_DIR", str(tmp_path / "models_none"))
    monkeypatch.setenv("TEST_AVAILABLE_REC", "")
    monkeypatch.setenv("TEST_EXPECT_PRELOAD_REC", "0")
    missing_client = client_type(ocr_settings=OCRSettings(
        det="medium", rec="medium", flow=FLOW_DIRECT, qwen_model="2b",
        qwen_vision=True, game_script_enabled=True,
    ))
    try:
        missing_client.prepare()
        assert missing_client.recognize_boxes(frame, [(10, 10, 50, 30)]) is None
    finally:
        missing_client.close()


def test_live_model_client_non_contextual_qwen_translate_streams_with_index(
    monkeypatch, tmp_path, client_type, child_modules,
):
    from core.translation import live_models
    from core.settings.ocr_settings import FLOW_DIRECT, FLOW_PIVOT, OCRSettings

    child_modules("batch_stream_worker", """
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.setup import setup_models

        class FakeQwen:
            def __init__(self, model, server, context_size, *, rules, thinking):
                pass

            def __call__(self, texts, *, on_delta=None, cancel_event=None):
                assert on_delta is not None
                assert cancel_event is not None
                on_delta(0, "Một")
                on_delta(1, "Hai")
                return ["Một xong", "Hai xong"]

            def close(self):
                pass

        def pivot_loader(ja_model):
            def translate(texts):
                return [f"pivot:{text}" for text in texts]
            return translate

        orig_serve = live_inference_worker._serve

        # Spy on incoming requests to assert stream=True on FLOW_DIRECT and omitted on FLOW_PIVOT.
        orig_read_packet = live_inference_worker.read_packet

        def checked_read_packet(stream):
            packet = orig_read_packet(stream)
            if packet is not None and packet[0].get("op") == "translate":
                if packet[0].get("flow") == "direct":
                    assert packet[0].get("stream") is True
                else:
                    assert "stream" not in packet[0]
            return packet

        live_inference_worker.read_packet = checked_read_packet
        live_inference_worker.load_translator = pivot_loader
        setup_models.qwen_model_path = lambda root, variant, quant: Path("test.gguf")
        setup_models.qwen_server_path = lambda root: Path("llama-server.exe")
        sys.modules["core.translation.live_qwen"] = SimpleNamespace(QwenTranslator=FakeQwen)
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "batch_stream_worker.py")

    direct_client = client_type(ocr_settings=OCRSettings(flow=FLOW_DIRECT, history_turns=0))
    try:
        seen = []
        assert direct_client.translate(
            ["A", "B"], on_partial=lambda idx, text: seen.append((idx, text)),
        ) == ["Một xong", "Hai xong"]
        assert seen == [(0, "Một"), (1, "Hai")]
    finally:
        direct_client.close()

    pivot_client = client_type(ocr_settings=OCRSettings(flow=FLOW_PIVOT))
    try:
        pivot_seen = []
        assert pivot_client.translate(
            ["A", "B"], on_partial=lambda idx, text: pivot_seen.append((idx, text)),
        ) == ["pivot:A", "pivot:B"]
        assert pivot_seen == []
    finally:
        pivot_client.close()


def test_worker_handles_truncated_stdin_packet_and_write_lock_serialization(
    monkeypatch, tmp_path, client_type, child_modules,
):
    from core.translation import live_models
    from core.settings.ocr_settings import FLOW_DIRECT, OCRSettings

    child_modules("edge_pipe_worker", """
        import os
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker
        from core.setup import setup_models
        from core.translation.live_qwen import QwenCancelledError

        class FakeQwen:
            def __init__(self, model, server, context_size, *, rules, thinking):
                pass

            def __call__(self, texts, *, on_delta=None, cancel_event=None):
                if texts == ["abort-batch"]:
                    on_delta(0, "p0")
                    assert cancel_event is not None and cancel_event.wait(5)
                    raise QwenCancelledError("aborted batch")
                return [f"ok:{os.getpid()}:{text}" for text in texts]

            def close(self):
                pass

        setup_models.qwen_model_path = lambda root, variant, quant: Path("test.gguf")
        setup_models.qwen_server_path = lambda root: Path("llama-server.exe")
        sys.modules["core.translation.live_qwen"] = SimpleNamespace(
            QwenTranslator=FakeQwen, QwenCancelledError=QwenCancelledError,
        )
        live_inference_worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "edge_pipe_worker.py")

    client = client_type(ocr_settings=OCRSettings(flow=FLOW_DIRECT, history_turns=0))
    try:
        seen = []

        def on_partial(idx, text):
            seen.append((idx, text))
            client.cancel()

        with pytest.raises(live_models.LiveRequestCancelled):
            client.translate(["abort-batch"], on_partial=on_partial)
        assert seen == [(0, "p0")]
        pid_reply = client.translate(["after-batch-cancel"])
        assert pid_reply[0].startswith("ok:")

        # Verify cancel() and exchange()'s write_packet share _write_lock and never overlap.
        assert client._write_lock.acquire(blocking=False)
        client._write_lock.release()
        client.cancel()  # Safe no-op when idle.

        # Truncated header on worker stdin must propagate ValueError and terminate the worker cleanly.
        proc = client._process
        proc.stdin.write(b"\x00\x00\x00")
        proc.stdin.close()
        assert proc.wait(timeout=5) != 0
        assert live_models.read_packet(proc.stdout) is None
    finally:
        client.close()


def test_live_model_client_cancel_checks_active_request_id(client_type):
    import io
    from core.translation import live_models

    written = io.BytesIO()

    class FakeStdin:
        def write(self, data):
            return written.write(data)

        def flush(self):
            pass

    def read_packets():
        written.seek(0)
        packets = []
        while (pkt := live_models.read_packet(written)) is not None:
            packets.append(pkt[0])
        return packets

    client = client_type()
    client._process = SimpleNamespace(stdin=FakeStdin())
    assert client.active_request_id is None

    # No active request -> cancel is a no-op.
    client.cancel()
    client.cancel(request_id=1)
    assert written.tell() == 0

    client._active_request_id = 2
    assert client.active_request_id == 2

    # Stale request_id=1 does NOT send a cancel packet when request 2 is active.
    client.cancel(request_id=1)
    assert written.tell() == 0

    # Matching request_id=2 sends cancel for 2.
    client.cancel(request_id=2)
    # Unkeyed cancel() still cancels active request 2.
    client.cancel()
    assert read_packets() == [
        {"op": "cancel", "request_id": 2},
        {"op": "cancel", "request_id": 2},
    ]

    # Closed client does not send cancel.
    size_before = written.tell()
    client._closed = True
    client.cancel(request_id=2)
    assert written.tell() == size_before


def test_recognize_filters_low_confidence_and_giant_sparse_latin_hallucinations():
    from core.translation.live_inference_worker import _recognize

    def poly(x1, y1, x2, y2):
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # 1. Screenshot 2 simulation: giant collar-bow "JN" outlier + low-confidence boxes alongside real dialogue & HUD.
    screenshot_ocr = SimpleNamespace(
        predict=lambda img, **kwargs: [{
            "rec_polys": [
                poly(330, 80, 610, 210),    # h=130 giant collar-bow hallucination "JN"
                poly(75, 99, 294, 129),     # h=30 speaker name
                poly(266, 178, 592, 214),   # h=36 dialogue line
                poly(400, 300, 440, 324),   # h=24 low rec_score short Latin "II"
                poly(450, 300, 490, 324),   # h=24 low det_score short Latin "AB"
                poly(100, 350, 260, 380),   # h=30 low rec_score Japanese
                poly(100, 400, 260, 430),   # h=30 low det_score Japanese
                poly(1020, 160, 1070, 186), # h=26 valid HUD button "OK"
                poly(1100, 160, 1180, 188), # h=28 valid 4-char HUD button "Auto"
            ],
            "rec_texts": [
                "JN",
                "デアリングタクト",
                "一緒の風を、感じた方だから。",
                "II",
                "AB",
                "ノイズ文字",
                "薄い文字",
                "OK",
                "Auto",
            ],
            "rec_scores": [0.95, 0.96, 0.94, 0.62, 0.91, 0.45, 0.90, 0.96, 0.92],
            "det_scores": [0.88, 0.91, 0.89, 0.85, 0.65, 0.80, 0.42, 0.90, 0.85],
        }],
    )
    assert _recognize(screenshot_ocr, frame) == [
        ((75, 99, 294, 129), "デアリングタクト"),
        ((266, 178, 592, 214), "一緒の風を、感じた方だから。"),
        ((1020, 160, 1070, 186), "OK"),
        ((1100, 160, 1180, 188), "Auto"),
    ]

    # 2. Without any non-short-Latin anchor boxes (median_h is None), a >=72x72 short-Latin blob is dropped,
    #    while a normal small button "OK" is kept.
    no_anchor_ocr = SimpleNamespace(
        predict=lambda img, **kwargs: [{
            "rec_polys": [
                poly(330, 80, 610, 210),    # 280x130 giant "JN"
                poly(1020, 160, 1070, 186), # 50x26 normal "OK"
            ],
            "rec_texts": ["JN", "OK"],
            "rec_scores": [0.95, 0.96],
            "det_scores": [0.88, 0.90],
        }],
    )
    assert _recognize(no_anchor_ocr, frame) == [((1020, 160, 1070, 186), "OK")]

    # 3. Non-finite (NaN / inf) scores fail closed and are rejected for both short Latin and Japanese lines.
    nan_ocr = SimpleNamespace(
        predict=lambda img, **kwargs: [{
            "rec_polys": [
                poly(10, 20, 160, 50),
                poly(10, 60, 160, 90),
                poly(10, 100, 60, 126),
                poly(10, 140, 160, 170),
                poly(10, 180, 160, 210),
            ],
            "rec_texts": ["無効スコア", "検出異常", "OK", "無限大", "正常な台詞"],
            "rec_scores": [float("nan"), 0.95, 0.95, float("inf"), 0.94],
            "det_scores": [0.90, float("nan"), float("nan"), 0.90, 0.91],
        }],
    )
    assert _recognize(nan_ocr, frame) == [((10, 180, 160, 210), "正常な台詞")]

    # 4. Legacy mock OnnxOCR omitting rec_scores and det_scores passes cleanly without crashing.
    legacy_ocr = SimpleNamespace(
        predict=lambda img, **kwargs: [{
            "rec_polys": [poly(10, 20, 110, 50)],
            "rec_texts": ["  hello "],
        }],
    )
    assert _recognize(legacy_ocr, frame) == [((10, 20, 110, 50), "hello")]


def test_filter_ocr_detections_scales_giant_limit_and_keeps_high_confidence_short_latin():
    from core.translation.live_inference_worker import _filter_ocr_detections, _recognize

    def poly(x1, y1, x2, y2):
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    # 1. Backward-compatible call without frame_height uses giant_limit=72 and keeps crisp high-conf tokens.
    entries_default = [
        ((10, 10, 90, 90), "DIO", 0.96, 0.88),  # 80x80 crisp high-conf -> kept
        ((100, 10, 180, 90), "JN", 0.95, 0.88), # 80x80 rec<0.96 -> dropped
        ((200, 10, 280, 90), "AB", 0.98, 0.87), # 80x80 det<0.88 -> dropped
    ]
    assert _filter_ocr_detections(entries_default) == [((10, 10, 90, 90), "DIO")]

    # 2. 4K frame (height=2160) scales giant_limit to round(2160 * 0.14) = 302.
    entries_4k = [
        ((10, 10, 130, 100), "OK", 0.90, 0.80),   # 120x90 < 302 -> kept even below 0.96/0.88
        ((200, 10, 510, 320), "JN", 0.95, 0.88),  # 310x310 >= 302, rec<0.96 -> dropped
        ((600, 10, 910, 320), "2B", 0.96, 0.88),  # 310x310 >= 302, high-conf -> kept
    ]
    assert _filter_ocr_detections(entries_4k, frame_height=2160) == [
        ((10, 10, 130, 100), "OK"),
        ((600, 10, 910, 320), "2B"),
    ]

    # 3. Speaker-only small crop (height=100) clamps giant_limit to 72 and protects crisp high-conf names.
    entries_small = [
        ((5, 5, 85, 85), "2B", 0.97, 0.90),   # 80x80 high-conf -> kept
        ((100, 5, 180, 85), "JN", 0.94, 0.85), # 80x80 blurry -> dropped
    ]
    assert _filter_ocr_detections(entries_small, frame_height=100) == [((5, 5, 85, 85), "2B")]

    # 4. _recognize passes frame height into _filter_ocr_detections.
    frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    ocr_4k = SimpleNamespace(
        predict=lambda img, **kwargs: [{
            "rec_polys": [
                poly(10, 10, 130, 100),    # 120x90 "OK"
                poly(200, 10, 520, 330),   # 320x320 "JN"
            ],
            "rec_texts": ["OK", "JN"],
            "rec_scores": [0.90, 0.94],
            "det_scores": [0.80, 0.85],
        }],
    )
    assert _recognize(ocr_4k, frame_4k) == [((10, 10, 130, 100), "OK")]


def test_worker_launches_isolated_and_bootstraps_runtime_ahead_of_site_packages(
    monkeypatch, tmp_path, client_type,
):
    import os
    from pathlib import Path

    from core.translation import live_models

    poisoned = tmp_path / "poisoned"
    (poisoned / "core").mkdir(parents=True)
    (poisoned / "core" / "__init__.py").write_text("raise AssertionError('poisoned PYTHONPATH imported')\n", encoding="utf-8")
    marker = tmp_path / "sitecustomize_ran"
    (poisoned / "sitecustomize.py").write_text(
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran', encoding='utf-8')\n",
        encoding="utf-8",
    )
    runtime = tmp_path / "live-runtime"
    runtime.mkdir()

    monkeypatch.setenv("MANGALENS_LIVE_PYTHON", sys.executable)
    monkeypatch.setenv("LIVE_PYTHONPATH", str(runtime))
    monkeypatch.setenv("PYTHONPATH", str(poisoned))

    worker_env = live_models._worker_environment()
    assert str(poisoned) not in worker_env.get("PYTHONPATH", "").split(os.pathsep)

    commands = []
    real_popen = subprocess.Popen

    def record_popen(command, *args, **kwargs):
        commands.append(command)
        return real_popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", record_popen)
    client = client_type()
    try:
        with pytest.raises(live_models.LiveModelError, match="Unknown live inference request"):
            client._request({"op": "isolation_probe"})
    finally:
        client.close()

    assert len(commands) == 1
    assert commands[0] == [sys.executable, "-E", "-s", "-u", str(live_models._WORKER)]
    assert not marker.exists()

    # Verify a real -E -s subprocess importing live_inference_worker places runtime before root before site-packages.
    probe = subprocess.run(
        [
            sys.executable, "-E", "-s", "-c",
            (
                "import json, sys; from pathlib import Path; "
                "sys.path.insert(0, str(Path.cwd() / 'core' / 'translation')); "
                "import live_inference_worker as w; "
                "print(json.dumps({'ignore_env': sys.flags.ignore_environment, "
                "'no_user_site': sys.flags.no_user_site, 'path': sys.path, 'root': str(w._ROOT)}))"
            ),
        ],
        cwd=live_models._ROOT,
        env={**os.environ, "LIVE_PYTHONPATH": str(runtime), "PYTHONPATH": str(poisoned)},
        capture_output=True, text=True, check=True, timeout=15,
    )
    info = json.loads(probe.stdout)
    assert info["ignore_env"] == 1
    assert info["no_user_site"] == 1
    norm = [os.path.normcase(os.path.abspath(p)) if p else "" for p in info["path"]]
    runtime_norm = os.path.normcase(os.path.abspath(str(runtime)))
    root_norm = os.path.normcase(os.path.abspath(info["root"]))
    poisoned_norm = os.path.normcase(os.path.abspath(str(poisoned)))
    assert poisoned_norm not in norm
    assert norm[0] == runtime_norm
    assert norm[1] == root_norm
    assert norm.count(runtime_norm) == 1
    assert norm.count(root_norm) == 1

    # Also verify default models/live-runtime fallback when LIVE_PYTHONPATH is unset.
    from core.translation import live_inference_worker

    fake_root = tmp_path / "fake-root"
    default_runtime = fake_root / "models" / "live-runtime"
    default_runtime.mkdir(parents=True)
    saved_path = list(sys.path)
    try:
        sys.path[:] = [str(tmp_path / "site-packages"), str(fake_root)]
        live_inference_worker._bootstrap_sys_path(fake_root, env={})
        assert sys.path[:3] == [str(default_runtime), str(fake_root), str(tmp_path / "site-packages")]
    finally:
        sys.path[:] = saved_path


def test_worker_bootstrap_processes_pth_files_and_preserves_precedence(tmp_path):
    import os

    from core.translation import live_inference_worker

    fake_root = tmp_path / "fake-root"
    fake_root.mkdir()
    fake_runtime = tmp_path / "live-runtime"
    sub_pkg = fake_runtime / "win32_sub"
    sub_pkg.mkdir(parents=True)
    marker = tmp_path / "pth_executed"
    (sub_pkg / "pth_probe_mod.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ok', encoding='utf-8')\n",
        encoding="utf-8",
    )
    (fake_runtime / "pywin32_fake.pth").write_text(
        "win32_sub\nimport pth_probe_mod\n",
        encoding="utf-8",
    )
    missing_runtime = tmp_path / "does-not-exist"
    fake_site = tmp_path / "site-packages"
    fake_site.mkdir()

    saved_path = list(sys.path)
    try:
        sys.path[:] = [str(fake_site), str(fake_root)]
        live_inference_worker._bootstrap_sys_path(
            fake_root,
            env={"LIVE_PYTHONPATH": os.pathsep.join((str(fake_runtime), str(missing_runtime)))},
        )
        assert marker.read_text(encoding="utf-8") == "ok"
        norm = [os.path.normcase(os.path.abspath(p)) if p else "" for p in sys.path]
        expected_order = [
            os.path.normcase(os.path.abspath(str(p)))
            for p in (fake_runtime, sub_pkg, missing_runtime, fake_root, fake_site)
        ]
        assert norm == expected_order
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("pth_probe_mod", None)


def test_filter_ocr_detections_scales_giant_limit_for_wide_4k_dialogue_crop():
    from core.translation.live_inference_worker import _filter_ocr_detections, _recognize

    def poly(x1, y1, x2, y2):
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    entries = [
        ((20, 20, 140, 110), "OK", 0.90, 0.80),   # 120x90 button inside wide 4K crop -> kept
        ((300, 10, 620, 330), "JN", 0.94, 0.85),  # 320x320 >= 252 giant noise -> dropped
    ]
    assert _filter_ocr_detections(entries, frame_height=380, frame_width=3200) == [
        ((20, 20, 140, 110), "OK"),
    ]
    # Compact non-4K crop (400x380) keeps giant_limit at 72, dropping 120x90 low-conf short noise.
    assert _filter_ocr_detections(entries, frame_height=380, frame_width=400) == []

    crop_4k = np.zeros((380, 3200, 3), dtype=np.uint8)
    ocr_crop = SimpleNamespace(
        predict=lambda img, **kwargs: [{
            "rec_polys": [poly(20, 20, 140, 110), poly(300, 10, 620, 330)],
            "rec_texts": ["OK", "JN"],
            "rec_scores": [0.90, 0.94],
            "det_scores": [0.80, 0.85],
        }],
    )
    assert _recognize(ocr_crop, crop_4k) == [((20, 20, 140, 110), "OK")]


def test_qwen_temperature_validation_persistence_and_worker_hot_update(
    tmp_path, monkeypatch, child_modules, client_type,
):
    from core.settings.ocr_settings import FLOW_DIRECT, OCRSettings, PRESETS
    from core.translation import live_models

    s = OCRSettings(det="medium", rec="medium", flow="direct", qwen_model="2b", qwen_temperature=0.1 + 0.2)
    assert s.qwen_temperature == 0.3
    assert s.preset == "High"
    assert s.same_pipeline_as(PRESETS["High"])
    assert OCRSettings(flow="direct", qwen_temperature=-0.0).qwen_temperature == 0.0
    assert OCRSettings(flow="direct", qwen_temperature=0).qwen_temperature == 0.0
    assert OCRSettings(flow="direct", qwen_temperature=1.5).qwen_temperature == 1.5
    s.save(tmp_path)
    assert OCRSettings.load(tmp_path) == s

    for bad in (-0.1, 1.6, True, False, "0.5", None, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature"):
            OCRSettings(flow="direct", qwen_temperature=bad)

    OCRSettings._path(tmp_path).write_text('{"flow":"direct","qwen_temperature":9.9}', encoding="utf-8")
    assert OCRSettings.load(tmp_path).qwen_temperature == 0.0

    log_file = tmp_path / "qwen_temps.json"
    child_modules("qwen_temp_worker", f"""
        import json
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path.cwd() / "core" / "translation"))
        import live_inference_worker as worker
        from core.translation import live_qwen
        from core.setup import setup_models

        events = []
        log_path = Path({str(log_file)!r})

        class FakeQwen:
            def __init__(self, model_path, server_path, context_size, *,
                         rules="", thinking=False, mmproj_path=None, temperature=0.0):
                self._temperature = temperature
                self.report_phase = None
                self.last_token_count = 12
                events.append(("init", temperature))
                log_path.write_text(json.dumps(events), encoding="utf-8")

            def set_temperature(self, temperature):
                self._temperature = temperature
                events.append(("set", temperature))
                log_path.write_text(json.dumps(events), encoding="utf-8")

            def __call__(self, texts, *, on_delta=None, cancel_event=None):
                events.append(("batch", self._temperature))
                log_path.write_text(json.dumps(events), encoding="utf-8")
                return [f"t={{self._temperature}}:{{t}}" for t in texts]

            def translate_contextual(self, text, *, role, rules, speaker, history, glossary=(),
                                     on_delta=None, cancel_event=None):
                eff = 0.0 if role == "speaker" else self._temperature
                events.append(("ctx", role, eff))
                log_path.write_text(json.dumps(events), encoding="utf-8")
                return f"t={{eff}}:{{text}}"

            def translate_image(self, frame, *, role, rules, speaker, history,
                                on_delta=None, on_source=None, cancel_event=None):
                eff = 0.0 if role == "speaker" else self._temperature
                events.append(("img", role, eff))
                log_path.write_text(json.dumps(events), encoding="utf-8")
                return ("アトリ", f"t={{eff}}")

            def close(self):
                pass

        live_qwen.QwenTranslator = FakeQwen
        setup_models.qwen_model_path = lambda root, m, q: Path({str(tmp_path / 'm.gguf')!r})
        setup_models.qwen_mmproj_path = lambda root, m: Path({str(tmp_path / 'mm.gguf')!r})
        setup_models.qwen_server_path = lambda root: Path({str(tmp_path / 'srv.exe')!r})
        worker.main()
    """)
    monkeypatch.setattr(live_models, "_WORKER", tmp_path / "qwen_temp_worker.py")
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    client = client_type(ocr_settings=OCRSettings(
        det="medium", rec="medium", flow=FLOW_DIRECT, qwen_model="2b", qwen_temperature=0.2,
    ))
    try:
        assert client.translate(["こんにちは"]) == ["t=0.2:こんにちは"]
        client.set_qwen_temperature(0.8)
        assert client.translate(["ありがとう"]) == ["t=0.8:ありがとう"]
        assert client.translate_contextual(
            "アトリ", role="speaker", rules="", speaker="", history=(),
        ) == "t=0.0:アトリ"
        assert client.translate_contextual(
            "おはよう", role="dialogue", rules="", speaker="Atri", history=(),
        ) == "t=0.8:おはよう"
        with pytest.raises(ValueError, match="temperature"):
            client.set_qwen_temperature(1.6)
    finally:
        client.close()

    recorded = json.loads(log_file.read_text(encoding="utf-8"))
    assert [entry for entry in recorded if entry[0] == "init"] == [["init", 0.2]]
    assert ["batch", 0.2] in recorded
    assert ["batch", 0.8] in recorded
    assert ["ctx", "speaker", 0.0] in recorded
    assert ["ctx", "dialogue", 0.8] in recorded

    v_client = client_type(ocr_settings=OCRSettings(
        det="medium", rec="medium", flow=FLOW_DIRECT, qwen_model="2b", qwen_vision=True, qwen_temperature=0.5,
    ))
    try:
        assert v_client.translate_image(frame, role="dialogue", rules="", speaker="", history=()) == ("アトリ", "t=0.5")
        v_client.set_qwen_temperature(1.1)
        assert v_client.translate_image(frame, role="dialogue", rules="", speaker="", history=()) == ("アトリ", "t=1.1")
    finally:
        v_client.close()


