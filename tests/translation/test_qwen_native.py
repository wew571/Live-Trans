"""Regression coverage for the optional Windows Qwen bridge, no GPU required."""
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from core.translation import qwen_native as native
from core.translation.live_qwen import QwenCancelledError, QwenOutputError, QwenTranslator
from core.translation.qwen_dll import render_chat


def test_history_uses_the_no_think_template():
    messages = [
        {"role": role, "content": text}
        for role, text in [("system", "rules"), ("user", "行く"), ("assistant", "Đi"), ("user", "行かない")]
    ]
    prefix, prompt = render_chat(messages)
    assert prefix == "<|im_start|>system\nrules<|im_end|>\n"
    assert prompt == (prefix + "<|im_start|>user\n行く<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n\n</think>\n\nĐi<|im_end|>\n"
                      "<|im_start|>user\n行かない<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n\n</think>\n\n")


@pytest.fixture
def worker(tmp_path):
    q = native.WorkerQwen(tmp_path / "model", tmp_path / "server", 2500, temperature=0.7,
                          backend="vulkan", speculative="eagle3_v3")
    q._child = Mock(pid=None)
    q._loaded = True
    q._stop = Event()
    q._pipe = Mock()
    q._pipe.poll.return_value = True
    yield q
    q.close()


def chunk(text):
    return "chunk", {"choices": [{"delta": {"content": text}}]}


def finish():
    return "chunk", {"choices": [{"delta": {}, "finish_reason": "stop"}]}


def dialogue(q, **kwargs):
    return q.translate_contextual("Are you ready?", role="dialogue", speaker="", rules="",
                                  history=[("", "Hello", "Xin chào")], **kwargs)


def test_one_shot_preserves_sampling_and_retries_context_only(worker):
    worker._pipe.recv.side_effect = [("context", None), chunk("Sẵn sàng"), finish(), ("done", None)]
    assert dialogue(worker) == "Sẵn sàng"
    first, second = [call.args[0] for call in worker._pipe.send.call_args_list]
    assert first["temperature"] == 0.7 and first["top_k"] == 20
    assert first["repeat_penalty"] == 1.05 and first["min_p"] == 0.08 and first["top_p"] == 0.82
    assert len(first["messages"]) == 4 and len(second["messages"]) == 2
    assert worker.engine_name == "cpp-eagle3"


def test_cancel_drains_late_chunks_and_keeps_next_turn_clean(worker):
    cancel = Event()
    worker._pipe.recv.side_effect = [
        chunk("Đang"), chunk(" dịch"), ("cancelled", None),
        chunk("Sẵn sàng"), finish(), ("done", None),
    ]
    seen = []

    def stop(text):
        seen.append(text)
        cancel.set()

    with pytest.raises(QwenCancelledError):
        dialogue(worker, cancel_event=cancel, on_delta=stop)
    assert seen == ["Đang"] and worker._kv_last_completed is None
    assert dialogue(worker) == "Sẵn sàng"


def test_crash_after_partial_does_not_retry_or_commit(worker, monkeypatch):
    http = Mock()
    monkeypatch.setattr(QwenTranslator, "_start", http)
    worker._pipe.recv.side_effect = [chunk("Một"), EOFError()]
    with pytest.raises(QwenOutputError):
        dialogue(worker)
    http.assert_not_called()
    assert worker._kv_last_completed is None and worker.engine_name == "http"


def test_crash_before_output_replays_once_over_http(worker, monkeypatch):
    worker._pipe.recv.side_effect = EOFError()
    start = Mock()
    monkeypatch.setattr(QwenTranslator, "_start", start)

    def reply(*args, on_chunk, **kwargs):
        on_chunk(chunk("Sẵn sàng")[1])
        on_chunk(finish()[1])

    monkeypatch.setattr(QwenTranslator, "_request_stream", reply)
    assert dialogue(worker) == "Sẵn sàng"
    start.assert_called_once()
    assert worker.engine_name == "http"


@pytest.mark.parametrize("options", [
    {"thinking": True}, {"mmproj_path": Path("vision")}, {"backend": "cuda"},
    {"speculative": "dflash"}, {"speculative": "eagle3_v2"}, {"speculative": "none"},
])
def test_unsupported_modes_stay_on_http(options):
    q = native.WorkerQwen(Path("model"), Path("server"), 2500,
                          **({"backend": "vulkan", "speculative": "eagle3_v3"} | options))
    assert not q._eligible()
