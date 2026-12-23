"""Quality policy invariants shared by text, image and pivot callers."""

from collections import OrderedDict, deque
from pathlib import Path

import pytest

from core.live.live_text_processing import canonical_live_key, is_ocr_noise_variant
from core.live.live_translation import LiveTranslationSession


@pytest.mark.parametrize("left,right", [
    ("明日の朝はみんなと一緒に東京へ行きます。", "明日の朝はみんなと一緒に東京へ行きません。"),
    ("I can go to the station tomorrow.", "I can't go to the station tomorrow."),
    ("We will meet at the station tomorrow.", "We will meet in the station tomorrow."),
    ("We will travel to London next month.", "We will travel to Boston next month."),
])
def test_ocr_noise_cannot_hide_meaning_changes(left, right):
    assert not is_ocr_noise_variant(canonical_live_key(left), canonical_live_key(right))


@pytest.mark.parametrize("left,right", [
    ("Let's eat, grandma!", "Let's eat grandma!"),
    ("I like a nice day.", "I like an ice day."),
    ("I will re-sign tomorrow.", "I will resign tomorrow."),
    ("We can't leave.", "We cant leave."),
    ("（明日は東京へ行きます）", "明日は東京へ行きます"),
])
def test_cache_keys_preserve_word_boundaries_and_apostrophes(left, right):
    assert canonical_live_key(left) != canonical_live_key(right)


def test_source_normalization_preserves_meaning_and_raw_input():
    from core.translation.quality import normalize_source

    source = "  Cafe\u0301\ud800  can't\n  re-sign  −1.5  "
    assert normalize_source(source) == "Café can't\nre-sign −1.5"
    assert normalize_source(source, preserve_line_breaks=False) == "Café can't re-sign −1.5"
    assert "\ud800" in source


def test_contextual_cache_distinguishes_previous_turn_and_ignores_current_turn_echo():
    from core.translation.quality import contextual_cache_key

    base = ("dialogue", "Alice", "", "Thank you.", ())
    original = contextual_cache_key(*base, (("Bob", "Please wait.", "Chờ nhé."),))
    changed = contextual_cache_key(*base, (("Bob", "Go away.", "Đi đi."),))
    echo = contextual_cache_key(
        *base, (("Bob", "Please wait.", "Chờ nhé."), ("Alice", "Thank you.", "Cảm ơn.")),
    )
    assert original != changed
    assert original == echo


@pytest.mark.parametrize("source,output,complete,expected", [
    ("Hello", "Xin chào.", True, "valid"),
    ("Alice", "Alice", True, "valid"),
    ("……", "……", True, "valid"),
    ("Hi", "", True, "invalid"),
    ("Hi", "Xin chào", False, "invalid"),
    ("Hi", "<think>secret</think>Xin chào", True, "invalid"),
    ("Hi", "xin chào " * 12, True, "invalid"),
    ("Price: 30", "Giá: 300", True, "suspicious"),
])
def test_validation_distinguishes_hard_failures_from_uncertainty(source, output, complete, expected):
    from core.translation.quality import assess_translation

    result = assess_translation(source, output, complete=complete)
    assert result.status == expected
    assert result.accepted is (expected != "invalid")


class ContextModel:
    def __init__(self):
        self.calls = []

    def translate_contextual(self, text, **options):
        self.calls.append((text, options))
        return f"Translation {len(self.calls)}"


@pytest.mark.parametrize("original,changed", [
    ("明日の朝はみんなと一緒に東京へ行きます。", "明日の朝はみんなと一緒に東京へ行きません。"),
    ("I can go to the station tomorrow.", "I can't go to the station tomorrow."),
])
def test_meaning_change_in_same_ocr_box_is_translated_again(original, changed):
    model = ContextModel()
    session = LiveTranslationSession(lambda: model, group_dialogue=True, history_turns=2)
    history, cache, previous = deque(maxlen=2), OrderedDict(), ()
    try:
        for source in (original, changed):
            previous, _ = session._translate_ocr_lines(
                model, [((0, 0, 300, 40), source)], 0, "dialogue", "", "",
                history, previous, (0, 0), OrderedDict(), None, contextual_cache=cache,
            )
        assert previous[0].translation == "Translation 2"
        assert [turn.context[1] for turn in history] == [original, changed]
    finally:
        session.close()


def test_ocr_revisit_after_context_change_gets_a_fresh_translation():
    model = ContextModel()
    session = LiveTranslationSession(lambda: model, group_dialogue=True, history_turns=3)
    try:
        history, cache = deque(maxlen=3), OrderedDict()
        previous = ()
        results = []
        for source in ("Thank you very much.", "We are leaving now.", "Thank you very much."):
            previous, _ = session._translate_ocr_lines(
                model, [((0, 0, 300, 40), source)], 0, "dialogue", "", "Alice",
                history, previous, (0, 0), OrderedDict(), None, contextual_cache=cache,
            )
            results.append(previous[0].translation)
        assert results == ["Translation 1", "Translation 2", "Translation 3"]
    finally:
        session.close()


def test_same_ocr_source_with_new_speaker_or_rules_is_not_reused():
    model = ContextModel()
    session = LiveTranslationSession(lambda: model, group_dialogue=True, history_turns=2)
    history, cache, previous = deque(maxlen=2), OrderedDict(), ()
    try:
        for speaker, rules in (("Alice", ""), ("Bob", ""), ("Bob", "Be formal.")):
            previous, _ = session._translate_ocr_lines(
                model, [((0, 0, 300, 40), "Good morning.")], 0, "dialogue", rules, speaker,
                history, previous, (0, 0), OrderedDict(), None, contextual_cache=cache,
            )
        assert previous[0].translation == "Translation 3"
    finally:
        session.close()


@pytest.mark.parametrize("contextual", [False, True])
def test_invalid_output_is_never_reused_by_session(contextual):
    class Broken(ContextModel):
        def translate_contextual(self, text, **options):
            return "<think>hidden reasoning</think>"

        def translate(self, texts, **options):
            return ["<think>hidden reasoning</think>"] * len(texts)

    model = Broken()
    session = LiveTranslationSession(lambda: model, group_dialogue=contextual)
    cache, history = OrderedDict(), deque(maxlen=2)
    try:
        if contextual:
            lines, _ = session._translate_ocr_lines(
                model, [((0, 0, 300, 40), "Good morning.")], 0, "dialogue", "", "",
                history, (), (0, 0), OrderedDict(), None, contextual_cache=cache,
            )
        else:
            lines, _ = session._translate(model, [((0, 0, 300, 40), "Good morning.")], cache)
        assert lines == ()
        assert not cache
        assert not history
    finally:
        session.close()


def test_genuine_source_repetition_can_still_be_cached():
    class Model:
        calls = 0

        def translate(self, texts):
            self.calls += 1
            return texts

    model, cache = Model(), OrderedDict()
    detected = [((0, 0, 300, 40), "ha " * 25)]
    first, _ = LiveTranslationSession._translate(model, detected, cache)
    second, _ = LiveTranslationSession._translate(model, detected, cache)
    assert first == second
    assert model.calls == 1


def test_qwen_truncation_does_not_update_engine_history(monkeypatch):
    from core.translation.live_qwen import QwenOutputError, QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("server.exe"), 2500)
    monkeypatch.setattr(translator, "_start", lambda: None)
    monkeypatch.setattr(translator, "_request", lambda *a, **kw: {
        "choices": [{"message": {"content": "Unfinished"}, "finish_reason": "length"}],
    })
    with pytest.raises(QwenOutputError, match="truncated"):
        translator.translate_contextual("Hello there.", role="dialogue", rules="", speaker="", history=())
    assert translator._kv_last_completed is None


@pytest.mark.parametrize("vision", [False, True])
def test_cancel_after_network_reply_does_not_commit_qwen_state(monkeypatch, vision):
    from threading import Event
    import json
    import numpy as np
    from core.translation.live_qwen import QwenCancelledError, QwenTranslator

    translator = QwenTranslator(
        Path("test.gguf"), Path("server.exe"), 2500,
        mmproj_path=Path("mmproj.gguf") if vision else None,
    )
    cancel = Event()
    monkeypatch.setattr(translator, "_start", lambda: None)

    def request(*args, **kwargs):
        cancel.set()
        content = json.dumps({"status": "readable", "source": "Hello", "translation": "Xin chào"}) if vision else "Xin chào"
        return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(translator, "_complete", request)
    with pytest.raises(QwenCancelledError):
        if vision:
            translator.translate_image(
                np.zeros((20, 40, 3), dtype=np.uint8),
                role="dialogue", rules="", speaker="", history=(), cancel_event=cancel,
            )
        else:
            translator.translate_contextual(
                "Hello", role="dialogue", rules="", speaker="", history=(), cancel_event=cancel,
            )
    assert translator._kv_last_completed is None


@pytest.mark.parametrize("direct", [False, True])
def test_pivot_quality_preserves_batch_order_and_drops_only_invalid_items(monkeypatch, direct):
    from core.translation import live_translator

    received = []

    def ja_to_en(texts):
        return ["Hello", "<think>hidden</think>"]

    def en_to_vi(texts):
        received.extend(texts)
        return ["Xin chào" if text == "Hello" else "BAD" for text in texts]

    monkeypatch.setattr(live_translator, "_load_mitsua_translator", lambda: ja_to_en)
    monkeypatch.setattr(live_translator, "_load_custom_nllb_translator", lambda: ja_to_en)
    monkeypatch.setattr(live_translator, "_load_mbart_translator", lambda: en_to_vi)
    translate = live_translator.load_translator(direct_japanese=direct)
    result = translate(["こんにちは", "不正な出力", "Hello"])
    assert result == (["Hello", "", "Xin chào"] if direct else ["Xin chào", "", "Xin chào"])
    assert all("<think>" not in text for text in received)


def test_pivot_uses_shared_unicode_cleanup_without_merging_words(monkeypatch):
    from core.translation import live_translator

    received = []

    def translate(texts):
        received.extend(texts)
        return ["Bonjour"] * len(texts)

    monkeypatch.setattr(live_translator, "_load_mbart_translator", lambda: translate)
    live_translator.load_translator()(["  Cafe\u0301\ud800 can't  re-sign "])
    assert received == ["Café can't re-sign"]


def test_ct2_output_at_token_ceiling_without_eos_is_not_published(monkeypatch):
    import sys
    from types import SimpleNamespace
    from core.translation import live_translator

    class Model:
        def translate_batch(self, texts, **kwargs):
            return [
                SimpleNamespace(hypotheses=[["x"] * 96]),
                SimpleNamespace(hypotheses=[["hello", "</s>"]]),
            ]

    monkeypatch.setattr(live_translator, "require_ct2_checkpoint", lambda *a: Path("model"))
    monkeypatch.setattr(live_translator, "_load_portable_tokenizer", lambda *a: SimpleNamespace(
        encode=lambda text: [text], decode=lambda tokens: " ".join(tokens),
    ))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(
        get_cuda_device_count=lambda: 0, Translator=lambda *a, **kw: Model(),
    ))
    translate = live_translator._load_mitsua_translator()
    assert translate(["one", "two"]) == ["", "hello </s>"]


def test_onnx_direct_translation_drops_unfinished_batch_member(monkeypatch, tmp_path):
    import json
    import sys
    from types import SimpleNamespace
    import numpy as np
    from core.translation import live_translator

    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 2, "decoder_start_token_id": 0}))

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids")]

        def get_outputs(self):
            return [SimpleNamespace(name="logits")]

        def run(self, names, feed):
            logits = np.zeros((2, 1, 4))
            logits[0, 0, 2] = 1
            logits[1, 0, 3] = 1
            return [logits]

    monkeypatch.setattr(live_translator, "resolve_model", lambda *a: tmp_path)
    monkeypatch.setattr(live_translator, "_MAX_NEW_TOKENS", 3)
    monkeypatch.setattr(live_translator, "load_nllb_onnx_tokenizer", lambda *a, **kw: SimpleNamespace(
        token_to_id=lambda token: 1,
        encode_batch=lambda texts: [SimpleNamespace(ids=[1], attention_mask=[1])] * 2,
        decode_batch=lambda rows, **kw: ["Complete", "Unfinished"],
    ))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        SessionOptions=lambda: SimpleNamespace(),
        InferenceSession=lambda *a, **kw: Session(),
    ))
    translate = live_translator._load_custom_nllb_translator()
    assert translate(["one", "two"]) == ["Complete", ""]


@pytest.mark.parametrize("placeholder", ["本当にありがとう。", "[Ảnh]"])
def test_invalid_vision_output_never_enters_cache_or_history(placeholder):
    import numpy as np

    class Model:
        def detect_text(self, image):
            return [((0, 0, 80, 30), .95)]

        def translate_image(self, image, **kwargs):
            return placeholder, "<think>hidden</think>"

    model = Model()
    session = LiveTranslationSession(lambda: model, use_vision=True, history_turns=2)
    cache, history = OrderedDict(), deque(maxlen=2)
    try:
        lines, _ = session._translate_vision_crop(
            model, np.zeros((30, 80, 3), dtype=np.uint8), 0, "dialogue", "", "",
            history, (), (0, 0), contextual_cache=cache,
        )
        assert lines == ()
        assert not cache
        assert not history
    finally:
        session.close()


def test_script_can_replace_bad_vision_output_when_source_is_known():
    import numpy as np
    from core.game.live_game_script import GameScript, ScriptEntry

    class Model:
        def detect_text(self, image):
            return [((0, 0, 80, 30), .95)]

        def translate_image(self, image, **kwargs):
            return "こんにちは", "<think>hidden</think>"

    script = GameScript()
    script.replace((ScriptEntry("こんにちは", "Xin chào"),))
    session = LiveTranslationSession(Model, use_vision=True, game_script=script)
    try:
        lines, _ = session._translate_vision_crop(
            Model(), np.zeros((30, 80, 3), dtype=np.uint8), 0, "dialogue", "", "",
            deque(maxlen=2), (), (0, 0),
        )
        assert [line.translation for line in lines] == ["Xin chào"]
    finally:
        session.close()


def test_stale_ocr_result_cannot_commit_even_if_engine_ignores_cancel():
    from core.translation.live_models import LiveRequestCancelled

    model = ContextModel()
    session = LiveTranslationSession(lambda: model, group_dialogue=True, history_turns=2)
    cache, history = OrderedDict(), deque(maxlen=2)
    key = (session._generation, session._context_revision)

    def translate(text, **options):
        session.clear_context()
        return "Late result"

    model.translate_contextual = translate
    try:
        with pytest.raises(LiveRequestCancelled):
            session._translate_ocr_lines(
                model, [((0, 0, 300, 40), "Good morning.")], 0, "dialogue", "", "",
                history, (), (0, 0), OrderedDict(), key, contextual_cache=cache,
            )
        assert not cache
        assert not history
    finally:
        session.close()


@pytest.mark.parametrize("source", ["The sun is shining.", "今日はいい天気です。"])
def test_qwen_text_prompt_is_source_neutral_and_keeps_context(monkeypatch, source):
    from core.translation.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("server.exe"), 2500)
    payloads = []
    monkeypatch.setattr(translator, "_start", lambda: None)

    def request(endpoint, payload, **kwargs):
        payloads.append(payload)
        return {"choices": [{"message": {"content": "Một ngày đẹp trời."}}]}

    monkeypatch.setattr(translator, "_request", request)
    translator.translate_contextual(
        source, role="dialogue", rules="Keep names.", speaker="Alice",
        history=(("Bob", "Hello", "Xin chào"),), glossary=(("sun", "mặt trời"),),
    )
    messages = payloads[0]["messages"]
    assert "OCR" not in str(messages)
    assert source in messages[-1]["content"]
    assert "Alice" in messages[-1]["content"]
    assert "Keep names." in messages[-1]["content"]
    assert "mặt trời" in messages[-1]["content"]
    assert messages[-2] == {"role": "assistant", "content": "Xin chào"}


def test_qwen_text_history_normalizes_source_consistently_for_kv_reuse(monkeypatch):
    from core.translation.live_qwen import QwenTranslator

    translator = QwenTranslator(Path("test.gguf"), Path("server.exe"), 2500)
    payloads = []
    monkeypatch.setattr(translator, "_start", lambda: None)

    def request(endpoint, payload, **kwargs):
        payloads.append(payload)
        return {"choices": [{"message": {"content": "Bản dịch."}}]}

    monkeypatch.setattr(translator, "_request", request)
    raw_first = "一行目。\n\n「本当？\u3000すごい」"
    first_out = translator.translate_contextual(raw_first, role="dialogue", rules="", speaker="アリス", history=())
    translator.translate_contextual(
        "二行目。", role="dialogue", rules="", speaker="ハル", history=[("アリス", raw_first, first_out)],
    )
    assert payloads[1]["messages"][1] == payloads[0]["messages"][1]

