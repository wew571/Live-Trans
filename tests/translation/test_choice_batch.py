"""Regression coverage for Wave 2: choice batch formatting/parsing/fallback and ephemeral KV hints."""

from __future__ import annotations

from pathlib import Path
from queue import Queue
from unittest.mock import Mock

import pytest

from core.translation import qwen_native as native
from core.translation.choice_batch import (
    can_batch_choices,
    format_choice_batch_prompt,
    parse_choice_batch_final,
    parse_choice_batch_stream,
)
from core.translation.live_qwen import QwenTranslator


def test_can_batch_choices_gates_count_length_newlines_and_env(monkeypatch):
    monkeypatch.delenv("LIVE_QWEN_BATCH_CHOICES", raising=False)
    assert can_batch_choices(["駅前で待つ", "家に帰る"]) is True
    assert can_batch_choices(["One", "Two", "Three", "Four"]) is True
    assert can_batch_choices(["Only one"]) is False
    assert can_batch_choices(["1", "2", "3", "4", "5"]) is False
    assert can_batch_choices(["Line 1\nLine 2", "Other"]) is False
    assert can_batch_choices(["x" * 91, "Other"]) is False
    monkeypatch.setenv("LIVE_QWEN_BATCH_CHOICES", "0")
    assert can_batch_choices(["駅前で待つ", "家に帰る"]) is False


def test_choice_batch_streaming_strips_trailing_partial_tag_and_final_validates():
    sources = ["Open the door", "Wait outside", "Go home"]
    assert "[1] Open the door" in format_choice_batch_prompt(sources)

    assert parse_choice_batch_stream("[1] Mở", 3) == {0: "Mở"}
    assert parse_choice_batch_stream("[1] Mở cửa\n[2", 3) == {0: "Mở cửa"}
    assert parse_choice_batch_stream("[1] Mở cửa\n[2] Đợi bên ngoài\n[", 3) == {
        0: "Mở cửa",
        1: "Đợi bên ngoài",
    }

    valid = "[1] Mở cửa\n[2] Đợi bên ngoài\n[3] Về nhà"
    assert parse_choice_batch_final(valid, sources) == ["Mở cửa", "Đợi bên ngoài", "Về nhà"]

    # Missing item 3 -> rejected -> returns None so caller falls back safely.
    assert parse_choice_batch_final("[1] Mở cửa\n[2] Đợi bên ngoài", sources) is None
    # Swapped or duplicate indices -> rejected.
    assert parse_choice_batch_final("[1] Mở cửa\n[1] Đợi\n[3] Về nhà", sources) is None
    # Leading commentary -> rejected.
    assert parse_choice_batch_final("Dưới đây là bản dịch:\n" + valid, sources) is None


def test_qwen_translate_batch_contextual_batches_streams_and_falls_back_on_malformed(monkeypatch, tmp_path):
    q = QwenTranslator(tmp_path / "m.gguf", tmp_path / "server.exe", 3000)
    monkeypatch.setattr(q, "_start", Mock())
    seen_deltas: list[tuple[int, str]] = []
    ephemeral_flags: list[bool] = []

    def fake_complete(messages, max_tokens, *, on_delta=None, ephemeral_kv=False, **kwargs):
        ephemeral_flags.append(ephemeral_kv)
        if on_delta is not None:
            on_delta("[1] Mở ngăn kéo\n[")
            on_delta("[1] Mở ngăn kéo\n[2] Nhờ Atri\n[3] Nghỉ ngơi")
        return {
            "choices": [{
                "message": {"content": "[1] Mở ngăn kéo\n[2] Nhờ Atri\n[3] Nghỉ ngơi"},
                "finish_reason": "stop",
            }],
            "usage": {"total_tokens": 210},
        }

    monkeypatch.setattr(q, "_complete", fake_complete)
    out = q.translate_batch_contextual(
        ["引き出しを開ける", "", "アトリに頼む", "休む"],
        speaker="Natsuki",
        history=[("Atri", "鍵がありません。", "Không có chìa khóa.")],
        on_delta=lambda idx, txt: seen_deltas.append((idx, txt)),
    )
    assert out == ["Mở ngăn kéo", "", "Nhờ Atri", "Nghỉ ngơi"]
    assert ephemeral_flags == [True]
    assert seen_deltas == [
        (0, "Mở ngăn kéo"),
        (2, "Nhờ Atri"),
        (3, "Nghỉ ngơi"),
    ]

    # Malformed batch output (merged into 1 unnumbered line) falls back cleanly to individual calls.
    calls = []

    def malformed_then_individual(messages, max_tokens, *, ephemeral_kv=False, **kwargs):
        calls.append((ephemeral_kv, messages[-1]["content"]))
        if len(calls) == 1:
            return {"choices": [{"message": {"content": "Mở ngăn kéo và nghỉ ngơi"}, "finish_reason": "stop"}]}
        reply = "Mở ngăn kéo" if len(calls) == 2 else "Nghỉ ngơi"
        return {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}]}

    monkeypatch.setattr(q, "_complete", malformed_then_individual)
    out_fb = q.translate_batch_contextual(["引き出しを開ける", "休む"])
    assert out_fb == ["Mở ngăn kéo", "Nghỉ ngơi"]
    assert len(calls) == 3
    assert calls[0][0] is True
    assert calls[1][0] is False and calls[2][0] is False


def test_worker_qwen_marks_speaker_and_choice_batch_ephemeral_and_dialogue_non_ephemeral(tmp_path):
    q = native.WorkerQwen(tmp_path / "model", tmp_path / "server", 2500, backend="vulkan", speculative="eagle3_v3")
    packets: list[dict] = []
    q._child = Mock()
    q._loaded = True
    q._replies = Queue()
    q._write_host = lambda msg: packets.append(msg)

    def push_reply(req_id: int, text: str):
        q._replies.put(("packet", {"kind": "chunk", "id": req_id, "data": {"choices": [{"delta": {"content": text}}]}}))
        q._replies.put(("packet", {"kind": "chunk", "id": req_id, "data": {"choices": [{"delta": {}, "finish_reason": "stop"}]}}))
        q._replies.put(("packet", {"kind": "done", "id": req_id}))

    push_reply(1, "Catherine")
    push_reply(2, "Chào bạn.")
    push_reply(3, "[1] Đi tiếp\n[2] Quay lại")
    try:
        assert q.translate_contextual("Catherine", role="speaker", rules="", speaker="", history=[]) == "Catherine"
        assert q.translate_contextual("Hello there.", role="dialogue", rules="", speaker="Catherine", history=[]) == "Chào bạn."
        assert q.translate_batch_contextual(["Go ahead", "Turn back"]) == ["Đi tiếp", "Quay lại"]
        assert packets[0].get("ephemeral") is True
        assert "ephemeral" not in packets[1]
        assert packets[2].get("ephemeral") is True
    finally:
        q._child = None
        q.close()
