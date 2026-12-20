"""Regression coverage for the optional Windows Qwen bridge, no GPU required."""
import io
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.settings.ocr_settings import FLOW_DIRECT, OCRSettings, QWEN_4B, QWEN_9B
from core.translation import qwen_native as native
from core.translation import qwen_native_host as host
from core.translation.live_models import read_packet, write_packet
from core.translation.live_qwen import QwenCancelledError, QwenOutputError, QwenTranslator
from core.translation.qwen_dll import BRIDGE_ABI, _native_path_bytes, render_chat


class _PacketSink:
    """In-memory stdin capture that records framed JSON packets written by WorkerQwen."""

    def __init__(self):
        self._buf = io.BytesIO()
        self.packets: list[dict] = []

    def write(self, data: bytes):
        self._buf.write(data)
        return len(data)

    def flush(self):
        self._buf.seek(0)
        while (packet := read_packet(self._buf)) is not None:
            self.packets.append(packet[0])
        self._buf = io.BytesIO()

    def close(self):
        pass


class _BlockingPipe:
    """Thread-safe byte stream for driving qwen_native_host.serve() in-process."""

    def __init__(self):
        self._chunks: Queue[bytes | None] = Queue()
        self._buf = bytearray()
        self._closed = False

    def write(self, data: bytes):
        self._chunks.put(bytes(data))
        return len(data)

    def flush(self):
        pass

    def close(self):
        if not self._closed:
            self._closed = True
            self._chunks.put(None)

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        while size < 0 or len(self._buf) < size:
            chunk = self._chunks.get()
            if chunk is None:
                break
            self._buf.extend(chunk)
        if size < 0:
            data = bytes(self._buf)
            self._buf.clear()
            return data
        data = bytes(self._buf[:size])
        del self._buf[:size]
        return data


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
    sink = _PacketSink()
    child = Mock()
    child.stdin = sink
    child.stdout = None
    child.poll.return_value = None
    child.wait.return_value = 0
    q._child = child
    q._replies = Queue()
    q._loaded = True
    q._sent_packets = sink.packets
    yield q
    q.close()


def _push(worker, *items):
    for item in items:
        worker._replies.put(item)


def chunk(text, req_id=1):
    return ("packet", {"kind": "chunk", "id": req_id, "data": {"choices": [{"delta": {"content": text}}]}})


def finish(req_id=1):
    return ("packet", {"kind": "chunk", "id": req_id, "data": {"choices": [{"delta": {}, "finish_reason": "stop"}]}})


def done(req_id=1):
    return ("packet", {"kind": "done", "id": req_id})


def dialogue(q, **kwargs):
    return q.translate_contextual("Are you ready?", role="dialogue", speaker="", rules="",
                                  history=[("", "Hello", "Xin chào")], **kwargs)


def test_one_shot_preserves_sampling_and_retries_context_only(worker):
    _push(
        worker,
        ("packet", {"kind": "context", "id": 1}),
        chunk("Sẵn sàng", req_id=2),
        finish(req_id=2),
        done(req_id=2),
    )
    assert dialogue(worker) == "Sẵn sàng"
    gen = [p for p in worker._sent_packets if p.get("op") == "generate"]
    assert [p["id"] for p in gen] == [1, 2]
    first, second = gen[0]["payload"], gen[1]["payload"]
    assert first["temperature"] == 0.7 and first["top_k"] == 20
    assert first["repeat_penalty"] == 1.05 and first["min_p"] == 0.08 and first["top_p"] == 0.82
    assert len(first["messages"]) == 4 and len(second["messages"]) == 2
    assert worker.engine_name == "cpp-eagle3"


def test_cancel_drains_late_chunks_and_keeps_next_turn_clean(worker):
    cancel = Event()
    _push(
        worker,
        chunk("Đang", req_id=1),
        chunk(" dịch", req_id=1),
        ("packet", {"kind": "cancelled", "id": 1}),
        # Stale late chunk with old id=1 must be ignored by turn id=2.
        chunk("rác", req_id=1),
        chunk("Sẵn sàng", req_id=2),
        finish(req_id=2),
        done(req_id=2),
    )
    seen = []

    def stop(text):
        seen.append(text)
        cancel.set()

    with pytest.raises(QwenCancelledError):
        dialogue(worker, cancel_event=cancel, on_delta=stop)
    assert seen == ["Đang"] and worker._kv_last_completed is None
    cancels = [p for p in worker._sent_packets if p.get("op") == "cancel"]
    assert cancels == [{"op": "cancel", "id": 1}]
    assert dialogue(worker) == "Sẵn sàng"


def test_worker_cancel_sends_immediate_cancel_packet_once(worker):
    worker._active_request_id = 7
    worker.cancel()
    worker.cancel()
    assert [p for p in worker._sent_packets if p.get("op") == "cancel"] == [{"op": "cancel", "id": 7}]


def test_crash_after_partial_does_not_retry_or_commit(worker, monkeypatch):
    http = Mock()
    monkeypatch.setattr(QwenTranslator, "_start", http)
    _push(worker, chunk("Một", req_id=1), ("eof", None))
    with pytest.raises(QwenOutputError):
        dialogue(worker)
    http.assert_not_called()
    assert worker._kv_last_completed is None and worker.engine_name == "http"


def test_crash_before_output_replays_once_over_http(worker, monkeypatch):
    _push(worker, ("eof", None))
    start = Mock()
    monkeypatch.setattr(QwenTranslator, "_start", start)

    def reply(*args, on_chunk, **kwargs):
        on_chunk(chunk("Sẵn sàng")[1]["data"])
        on_chunk(finish()[1]["data"])

    monkeypatch.setattr(QwenTranslator, "_request_stream", reply)
    assert dialogue(worker) == "Sẵn sàng"
    start.assert_called_once()
    assert worker.engine_name == "http"


def test_host_serve_aborts_inflight_prefill_and_recovers_on_next_turn(tmp_path):
    in_pipe, out_pipe = _BlockingPipe(), _BlockingPipe()
    in_prefill = Event()
    aborted = Event()
    clear_calls = []

    class FakeNative:
        def __init__(self, *args, **kwargs):
            pass

        def _start(self):
            pass

        def abort(self):
            aborted.set()

        def clear_abort(self):
            clear_calls.append(True)
            aborted.clear()

        def close(self):
            pass

        def _request_stream(self, endpoint, payload, *, cancel_event, on_chunk):
            if payload.get("tag") == "prefill_block":
                in_prefill.set()
                assert aborted.wait(timeout=2.0), "cancel did not call abort() during prefill"
                raise QwenCancelledError("Cancelled in prefill")
            on_chunk({"choices": [{"delta": {"content": "Ổn"}}]})
            on_chunk({"choices": [{"delta": {}, "finish_reason": "stop"}]})

    server = Thread(target=host.serve, args=(in_pipe, out_pipe), kwargs={"native_cls": FakeNative}, daemon=True)
    server.start()
    try:
        write_packet(in_pipe, {
            "op": "init", "model": str(tmp_path / "m"), "server": str(tmp_path / "s"),
            "context": 2500, "speculative": "none", "draft": None,
        })
        assert read_packet(out_pipe)[0] == {"kind": "ready"}

        write_packet(in_pipe, {"op": "generate", "id": 1, "payload": {"tag": "prefill_block"}})
        assert in_prefill.wait(timeout=2.0)
        write_packet(in_pipe, {"op": "cancel", "id": 1})
        assert read_packet(out_pipe)[0] == {"kind": "cancelled", "id": 1}

        write_packet(in_pipe, {"op": "generate", "id": 2, "payload": {"tag": "ok"}})
        msg1 = read_packet(out_pipe)[0]
        msg2 = read_packet(out_pipe)[0]
        msg3 = read_packet(out_pipe)[0]
        assert msg1 == {"kind": "chunk", "id": 2, "data": {"choices": [{"delta": {"content": "Ổn"}}]}}
        assert msg2 == {"kind": "chunk", "id": 2, "data": {"choices": [{"delta": {}, "finish_reason": "stop"}]}}
        assert msg3 == {"kind": "done", "id": 2}
        assert len(clear_calls) == 2

        write_packet(in_pipe, {"op": "shutdown"})
    finally:
        in_pipe.close()
        server.join(timeout=2.0)
    assert not server.is_alive()


def test_host_serve_skips_request_cancelled_before_start(tmp_path):
    in_pipe, out_pipe = _BlockingPipe(), _BlockingPipe()
    calls = []

    class FakeNative:
        def __init__(self, *args, **kwargs):
            pass

        def _start(self):
            pass

        def abort(self):
            pass

        def clear_abort(self):
            pass

        def close(self):
            pass

        def _request_stream(self, *args, **kwargs):
            calls.append(args)

    server = Thread(target=host.serve, args=(in_pipe, out_pipe), kwargs={"native_cls": FakeNative}, daemon=True)
    server.start()
    try:
        write_packet(in_pipe, {
            "op": "init", "model": str(tmp_path / "m"), "server": str(tmp_path / "s"),
            "context": 2500, "speculative": "none", "draft": None,
        })
        assert read_packet(out_pipe)[0] == {"kind": "ready"}
        write_packet(in_pipe, {"op": "cancel", "id": 5})
        write_packet(in_pipe, {"op": "generate", "id": 5, "payload": {}})
        assert read_packet(out_pipe)[0] == {"kind": "cancelled", "id": 5}
        assert calls == []
        write_packet(in_pipe, {"op": "shutdown"})
    finally:
        in_pipe.close()
        server.join(timeout=2.0)


def test_launch_uses_isolated_subprocess_with_no_window_flag(tmp_path, monkeypatch):
    sink = _PacketSink()
    fake_proc = Mock()
    fake_proc.stdin = sink
    fake_proc.stdout = io.BytesIO(b"")
    fake_proc.poll.return_value = None
    fake_proc.wait.return_value = 0

    popen = Mock(return_value=fake_proc)
    monkeypatch.setattr(native.subprocess, "Popen", popen)
    monkeypatch.setattr(native, "_kill_with_worker", lambda _: None)
    monkeypatch.setattr(native.WorkerQwen, "_eligible", lambda self: True)

    q = native.WorkerQwen(tmp_path / "model.gguf", tmp_path / "llama-server.exe", 2500,
                          backend="vulkan", speculative="none")
    try:
        q.launch()
        args = popen.call_args.args[0]
        kwargs = popen.call_args.kwargs
        assert args[:4] == [sys.executable, "-E", "-s", "-u"]
        assert Path(args[4]).name == "qwen_native_host.py"
        assert kwargs["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
        assert kwargs["stderr"] == subprocess.DEVNULL
        assert sink.packets[0]["op"] == "init"
        assert sink.packets[0]["speculative"] == "none"
    finally:
        q.close()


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
    def asset(name):
        return SimpleNamespace(filename=name, size=1)

    def file(name):
        path = tmp_path / name
        path.write_bytes(b"x")
        return path

    monkeypatch.setattr(native.Native, "bridge", file(f"qwen_bridge_v{BRIDGE_ABI}.dll"))
    monkeypatch.setattr(native, "qwen_asset", lambda _, name: asset(name))
    monkeypatch.setattr(native, "_nvidia_vram_mib", lambda: (4096, 6144))
    options = {}
    if limit:
        monkeypatch.setattr(native, f"qwen_{spec}_asset", lambda _: asset(spec))
        options[f"{spec}_path"] = file(spec)
    q = native.WorkerQwen(file(quant), file("server"), 2500, backend="auto",
                          speculative=spec, **options)
    assert native.DRAFT_LIMITS[spec] == limit
    assert q._eligible() is True
    if limit:
        assert q._draft == tmp_path / spec
        q._draft.write_bytes(b"corrupt")
        assert not q._eligible()
        q._draft.write_bytes(b"x")
    monkeypatch.setattr(native, "_nvidia_vram_mib", lambda: (200, 6144))
    assert not q._eligible()


def test_supports_native_settings_gate(tmp_path, monkeypatch):
    bridge = tmp_path / f"qwen_bridge_v{BRIDGE_ABI}.dll"
    bridge.write_bytes(b"dll")
    monkeypatch.delenv("LIVE_QWEN_NATIVE", raising=False)
    base = OCRSettings(qwen_model=QWEN_4B, qwen_quant="Q4_K_M", qwen_speculative="none",
                       qwen_backend="auto", qwen_context=2500, qwen_vision=False, qwen_thinking=False)
    assert native.supports_native_settings(base, bridge_path=bridge) is (os.name == "nt")
    assert native.supports_native_settings(base, bridge_path=tmp_path / "missing.dll") is False
    assert native.supports_native_settings(OCRSettings(qwen_model=QWEN_9B), bridge_path=bridge) is False
    assert native.supports_native_settings(OCRSettings(flow=FLOW_DIRECT, qwen_vision=True), bridge_path=bridge) is False
    assert native.supports_native_settings(OCRSettings(qwen_thinking=True), bridge_path=bridge) is False
    assert native.supports_native_settings(OCRSettings(qwen_context=4096), bridge_path=bridge) is False
    assert native.supports_native_settings(OCRSettings(qwen_backend="cuda"), bridge_path=bridge) is False
    monkeypatch.setenv("LIVE_QWEN_NATIVE", "0")
    assert native.supports_native_settings(base, bridge_path=bridge) is False


def test_native_path_bytes_handles_ascii_and_unicode(tmp_path):
    ascii_path = tmp_path / "model.gguf"
    ascii_path.write_bytes(b"ok")
    assert _native_path_bytes(ascii_path) == str(ascii_path).encode("utf-8")

    uni_dir = tmp_path / "Người Dùng"
    uni_dir.mkdir()
    uni_path = uni_dir / "tệp.gguf"
    uni_path.write_bytes(b"ok")
    encoded = _native_path_bytes(uni_path)
    assert isinstance(encoded, bytes) and Path(encoded.decode("utf-8")).is_file()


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
