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
def test_unsupported_modes_or_missing_files_stay_on_http(options):
    q = native.WorkerQwen(Path("model"), Path("server"), 2500,
                          **({"backend": "vulkan", "speculative": "eagle3_v3"} | options))
    assert not q._eligible()


@pytest.mark.parametrize("quant", ["Q4_K_M", "UD-Q5_K_XL"])
@pytest.mark.parametrize("spec,limit", [
    ("eagle3_v1", 1), ("eagle3_v2", 2), ("eagle3_v3", 2), ("none", 0),
])
def test_native_selection_requires_exact_assets_and_headroom(tmp_path, monkeypatch, quant, spec, limit):
    from types import SimpleNamespace

    def asset(name):
        return SimpleNamespace(filename=name, size=1)

    def file(name):
        path = tmp_path / name
        path.write_bytes(b"x")
        return path

    monkeypatch.setattr(native.Native, "bridge", file("bridge.dll"))
    monkeypatch.setattr(native, "qwen_asset", lambda _, name: asset(name))
    monkeypatch.setattr(native, "_nvidia_vram_mib", lambda: (4096, 6144))
    options = {}
    if limit:
        monkeypatch.setattr(native, f"qwen_{spec}_asset", lambda _: asset(spec))
        options[f"{spec}_path"] = file(spec)
    q = native.WorkerQwen(file(quant), file("server"), 2500, backend="auto",
                          speculative=spec, **options)
    assert native.DRAFT_LIMITS[spec] == limit
    assert q._eligible() == (bool(limit) or quant == "UD-Q5_K_XL")
    if limit:
        assert q._draft == tmp_path / spec
        q._draft.write_bytes(b"corrupt")
        assert not q._eligible()
        q._draft.write_bytes(b"x")
    monkeypatch.setattr(native, "_nvidia_vram_mib", lambda: (200, 6144))
    assert not q._eligible()


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_vision_vulkan_ubatch_keeps_image_budget(tmp_path, monkeypatch, fast, enabled):
    from core.translation import live_qwen

    model = tmp_path / "Qwen3.5-4B-Q4_K_M.gguf"
    server, projector = tmp_path / "server", tmp_path / "projector"
    for path in (model, server, projector):
        path.touch()
    monkeypatch.setenv("LIVE_QWEN_NATIVE", str(int(enabled)))
    popen = Mock()
    monkeypatch.setattr(live_qwen.subprocess, "Popen", popen)
    monkeypatch.setattr(live_qwen, "_kill_with_worker", lambda _: None)
    q = QwenTranslator(model, server, 2500, backend="vulkan", mmproj_path=projector, vision_fast=fast)
    try:
        q.launch()
        args = popen.call_args.args[0]
        assert args[args.index("--image-max-tokens")+1] == "416"
        assert ("-ub" in args) == enabled
        if enabled:
            assert args[args.index("-ub")+1] == "128"
    finally:
        q.close()
