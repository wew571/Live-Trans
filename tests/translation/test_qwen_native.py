"""Regression coverage for the optional Windows Qwen bridge, no GPU required."""
import io
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.settings.ocr_settings import FLOW_DIRECT, OCRSettings, QWEN_2B, QWEN_4B, QWEN_4B_LIVE_V1, QWEN_9B, QWEN_27B
from core.translation import qwen_native as native
from core.translation import qwen_native_host as host
from core.translation.live_models import read_packet, write_packet
from core.translation.live_qwen import QwenCancelledError, QwenOutputError, QwenTranslator
from core.translation.qwen_dll import (
    BRIDGE_ABI,
    _ggml_gpu_vram_mib,
    _native_path_bytes,
    _verify_b13024_runtime,
    estimate_native_vram_mib,
    render_chat,
)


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
    q.active_backend = "vulkan"
    q.active_speculative = True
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
    init_kwargs = {}

    class FakeNative:
        def __init__(self, *args, **kwargs):
            init_kwargs.update(kwargs)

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
            "context": 4096, "backend": "cuda", "speculative": "none", "draft": None,
            "flash_attn": True, "kv_q8": True,
        })
        assert read_packet(out_pipe)[0] == {"kind": "ready"}
        assert init_kwargs["backend"] == "cuda"
        assert init_kwargs["flash_attn"] is True and init_kwargs["kv_q8"] is True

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


@pytest.mark.parametrize("backend,expect_fa,expect_kv_q8,expect_disable_graphs", [
    ("vulkan", False, False, False),
    ("cuda", True, True, True),
])
def test_launch_uses_isolated_subprocess_and_backend_flags(
    tmp_path, monkeypatch, backend, expect_fa, expect_kv_q8, expect_disable_graphs,
):
    sink = _PacketSink()
    fake_proc = Mock()
    fake_proc.stdin = sink
    fake_proc.stdout = io.BytesIO(b"")
    fake_proc.poll.return_value = None
    fake_proc.wait.return_value = 0

    popen = Mock(return_value=fake_proc)
    monkeypatch.setattr(native.subprocess, "Popen", popen)
    monkeypatch.setattr(native, "_kill_with_worker", lambda _: None)
    server_path = tmp_path / "llama-server.exe"
    plan = native._NativePlan(
        backend=backend, server_path=server_path, speculative="none",
        draft_path=None, flash_attn=expect_fa, kv_q8=expect_kv_q8,
    )
    monkeypatch.setattr(native.WorkerQwen, "_resolve_native_plan", lambda self: plan)

    q = native.WorkerQwen(tmp_path / "model.gguf", server_path, 4096,
                          backend=backend, speculative="none")
    try:
        q.launch()
        args = popen.call_args.args[0]
        kwargs = popen.call_args.kwargs
        assert args[:4] == [sys.executable, "-E", "-s", "-u"]
        assert Path(args[4]).name == "qwen_native_host.py"
        assert kwargs["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
        assert kwargs["stderr"] == subprocess.DEVNULL
        assert (kwargs["env"].get("GGML_CUDA_DISABLE_GRAPHS") == "1") is expect_disable_graphs
        init = sink.packets[0]
        assert init["op"] == "init"
        assert init["backend"] == backend
        assert init["flash_attn"] is expect_fa
        assert init["kv_q8"] is expect_kv_q8
    finally:
        q.close()


@pytest.mark.parametrize("options", [
    {"thinking": True}, {"mmproj_path": Path("vision")}, {"speculative": "dflash"},
    {"speculative": "eagle3_v2"}, {"speculative": "none"},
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
    monkeypatch.setattr(native, "qwen_asset", lambda v, q: asset(f"{v}-{q}"))
    monkeypatch.setattr(native, "_nvidia_vram_mib", lambda: (4096, 6144))
    options = {}
    if limit:
        monkeypatch.setattr(native, f"qwen_{spec}_asset", lambda v: asset(spec) if v == "4b" else None)
        options[f"{spec}_path"] = file(spec)
    q = native.WorkerQwen(file(f"4b-{quant}"), file("server"), 2500, backend="auto",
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


def test_native_selection_supports_2b_9b_large_context_amd_intel_and_cuda(tmp_path, monkeypatch):
    def asset(name):
        return SimpleNamespace(filename=name, size=1)

    def file(name):
        path = tmp_path / name
        path.write_bytes(b"x")
        return path

    monkeypatch.setattr(native.Native, "bridge", file(f"qwen_bridge_v{BRIDGE_ABI}.dll"))
    monkeypatch.setattr(native, "qwen_asset", lambda v, q: asset(f"{v}-{q}"))
    monkeypatch.setattr(native, "qwen_eagle3_v3_asset", lambda v: asset("e3") if v == "4b" else None)

    vulkan_srv = file("vulkan-server")
    cuda_srv = file("cuda-server")

    # AMD/Intel GPU on Vulkan (nvidia-smi returns None): allowed into subprocess where ggml checks VRAM.
    monkeypatch.setattr(native, "_nvidia_vram_mib", lambda: None)
    q_amd = native.WorkerQwen(file("2b-Q4_K_M"), vulkan_srv, 8192, backend="vulkan", speculative="eagle3_v3")
    plan_amd = q_amd._resolve_native_plan()
    assert plan_amd is not None
    assert plan_amd.backend == "vulkan" and plan_amd.speculative == "none" and plan_amd.draft_path is None
    assert plan_amd.flash_attn is False and plan_amd.kv_q8 is False

    # CUDA backend without NVIDIA GPU must stay on HTTP.
    q_cuda_no_nv = native.WorkerQwen(file("2b-Q4_K_M"), vulkan_srv, 4096, backend="cuda",
                                     cuda_server_path=cuda_srv, speculative="none")
    assert q_cuda_no_nv._resolve_native_plan() is None

    # CUDA backend with NVIDIA GPU enables flash_attn and kv_q8 when tight.
    monkeypatch.setattr(native, "_nvidia_vram_mib", lambda: (1000, 6144))
    q_cuda = native.WorkerQwen(file("9b-IQ4_XS"), vulkan_srv, 4096, backend="cuda",
                               cuda_server_path=cuda_srv, speculative="none")
    plan_cuda = q_cuda._resolve_native_plan()
    assert plan_cuda is not None
    assert plan_cuda.backend == "cuda" and plan_cuda.server_path == cuda_srv
    assert plan_cuda.flash_attn is True and plan_cuda.kv_q8 is True

    # Context scaling enforces larger headroom for high context on tight VRAM.
    monkeypatch.setattr(native, "_nvidia_vram_mib", lambda: (700, 6144))
    q_hi_ctx = native.WorkerQwen(file("4b-Q4_K_M"), vulkan_srv, 12000, backend="vulkan", speculative="none")
    assert q_hi_ctx._resolve_native_plan() is None


def test_engine_name_reports_vulkan_and_cuda_variants(tmp_path):
    q = native.WorkerQwen(tmp_path / "m", tmp_path / "s", 2500)
    assert q.engine_name == "http"
    q._loaded = True
    q.active_backend, q.active_speculative = "vulkan", False
    assert q.engine_name == "cpp"
    q.active_backend, q.active_speculative = "vulkan", True
    assert q.engine_name == "cpp-eagle3"
    q.active_backend, q.active_speculative = "cuda", False
    assert q.engine_name == "cpp-cuda"
    q.active_backend, q.active_speculative = "cuda", True
    assert q.engine_name == "cpp-cuda-eagle3"


def test_estimate_native_vram_mib_scales_with_model_context_and_backend():
    base_4b = estimate_native_vram_mib(2614, 129, 2500, backend="vulkan")
    assert base_4b == pytest.approx(2614 + 129 + 600)
    hi_ctx = estimate_native_vram_mib(2614, 0, 8000, backend="vulkan")
    assert hi_ctx == pytest.approx(2614 + 600 + 5 * 60)
    cuda_fp16 = estimate_native_vram_mib(5400, 0, 8000, backend="cuda", kv_q8=False)
    cuda_q8 = estimate_native_vram_mib(5400, 0, 8000, backend="cuda", kv_q8=True)
    assert cuda_q8 < cuda_fp16


def test_verify_b13024_runtime_for_cuda_manifest_and_tamper(tmp_path):
    cuda_dir = tmp_path / "b13024-cuda"
    cuda_dir.mkdir()
    files = {"llama.dll": b"llama", "ggml-cuda.dll": b"cuda", "cudart64_12.dll": b"rt"}
    for name, body in files.items():
        (cuda_dir / name).write_bytes(body)
    (cuda_dir / "installed.json").write_text(
        json.dumps({name: len(body) for name, body in files.items()}), encoding="utf-8",
    )
    _verify_b13024_runtime(cuda_dir, "cuda")

    (cuda_dir / "llama.dll").write_bytes(b"tampered-size")
    with pytest.raises(RuntimeError, match="verification failed"):
        _verify_b13024_runtime(cuda_dir, "cuda")

    wrong_dir = tmp_path / "b12621-cuda"
    wrong_dir.mkdir()
    (wrong_dir / "llama.dll").write_bytes(b"llama")
    with pytest.raises(RuntimeError, match="b13024 CUDA"):
        _verify_b13024_runtime(wrong_dir, "cuda")


def test_ggml_gpu_vram_mib_picks_largest_gpu_and_skips_cpu():
    class FakeGgml:
        def __init__(self, devices):
            self._devices = devices
            self.ggml_backend_dev_count = self._count
            self.ggml_backend_dev_get = self._get
            self.ggml_backend_dev_type = self._type
            self.ggml_backend_dev_memory = self._memory

        def _count(self):
            return len(self._devices)

        def _get(self, i):
            return i + 1

        def _type(self, dev):
            return self._devices[dev - 1][0]

        def _memory(self, dev, free_ptr, total_ptr):
            _, free_mib, total_mib = self._devices[dev - 1]
            free_ptr._obj.value = free_mib * 1024 * 1024
            total_ptr._obj.value = total_mib * 1024 * 1024

    # CPU (0), small iGPU (2), discrete GPU (1) -> selects discrete GPU.
    ggml = FakeGgml([(0, 16000, 32000), (2, 1500, 2048), (1, 5100, 8192)])
    assert _ggml_gpu_vram_mib(ggml) == (5100, 8192)
    assert _ggml_gpu_vram_mib(FakeGgml([(0, 16000, 32000)])) is None


def test_supports_native_settings_gate(tmp_path, monkeypatch):
    bridge = tmp_path / f"qwen_bridge_v{BRIDGE_ABI}.dll"
    bridge.write_bytes(b"dll")
    monkeypatch.delenv("LIVE_QWEN_NATIVE", raising=False)
    for model, quant, backend, ctx in [
        (QWEN_2B, "Q4_K_M", "auto", 2500),
        (QWEN_4B, "Q4_K_M", "vulkan", 6000),
        (QWEN_4B_LIVE_V1, "Q4_K_M", "vulkan", 3000),
        (QWEN_4B_LIVE_V1, "IQ4_XS", "cuda", 3000),
        (QWEN_9B, "IQ4_XS", "cuda", 4096),
        (QWEN_27B, "Q4_K_M", "auto", 8000),
    ]:
        s = OCRSettings(qwen_model=model, qwen_quant=quant, qwen_speculative="none",
                        qwen_backend=backend, qwen_context=ctx, qwen_vision=False, qwen_thinking=False)
        assert native.supports_native_settings(s, bridge_path=bridge) is (os.name == "nt")

    for spec in ("eagle3_v4", "eagle3_v5"):
        s_sing = OCRSettings(flow=FLOW_DIRECT, qwen_model=QWEN_4B_LIVE_V1, qwen_quant="Q4_K_M",
                             qwen_speculative=spec, qwen_backend="vulkan", qwen_context=3000)
        assert native.supports_native_settings(s_sing, bridge_path=bridge) is (os.name == "nt")

    base = OCRSettings(qwen_model=QWEN_4B, qwen_quant="Q4_K_M", qwen_speculative="none",
                       qwen_backend="auto", qwen_context=2500, qwen_vision=False, qwen_thinking=False)
    assert native.supports_native_settings(base, bridge_path=tmp_path / "missing.dll") is False
    assert native.supports_native_settings(OCRSettings(flow=FLOW_DIRECT, qwen_vision=True), bridge_path=bridge) is False
    assert native.supports_native_settings(OCRSettings(qwen_thinking=True), bridge_path=bridge) is False
    assert native.supports_native_settings(OCRSettings(qwen_speculative="dflash"), bridge_path=bridge) is False
    monkeypatch.setenv("LIVE_QWEN_NATIVE", "0")
    assert native.supports_native_settings(base, bridge_path=bridge) is False


def test_native_selection_matches_singularity_v4_v5_per_quant_and_blocks_vocab_mismatch(tmp_path, monkeypatch):
    def asset(name):
        return SimpleNamespace(filename=name, size=1)

    def file(name):
        path = tmp_path / name
        path.write_bytes(b"x")
        return path

    monkeypatch.setattr(native.Native, "bridge", file(f"qwen_bridge_v{BRIDGE_ABI}.dll"))
    monkeypatch.setattr(native, "qwen_asset", lambda v, q: asset(f"{v}-{q}"))
    monkeypatch.setattr(native, "_nvidia_vram_mib", lambda: (4096, 6144))
    monkeypatch.setattr(
        native, "qwen_eagle3_v4_asset",
        lambda v, q="Q4_K_M": asset(f"v4-{q}") if v == QWEN_4B_LIVE_V1 else None,
    )
    monkeypatch.setattr(
        native, "qwen_eagle3_v5_asset",
        lambda v, q="Q4_K_M": asset(f"v5-{q}") if v == QWEN_4B_LIVE_V1 and q in ("IQ4_XS", "Q4_K_M") else None,
    )
    monkeypatch.setattr(
        native, "qwen_eagle3_v3_asset",
        lambda v: asset("v3-4b") if v == QWEN_4B else None,
    )
    srv = file("server")

    # v5 pairs 1-to-1 with Q4_K_M and IQ4_XS
    for quant in ("Q4_K_M", "IQ4_XS"):
        draft = file(f"v5-{quant}")
        q = native.WorkerQwen(file(f"4b-live-v1-{quant}"), srv, 3000, backend="vulkan",
                              speculative="eagle3_v5", eagle3_v5_path=draft)
        plan = q._resolve_native_plan()
        assert plan is not None and plan.speculative == "eagle3_v5" and plan.draft_path == draft
        assert native.DRAFT_LIMITS["eagle3_v5"] == 2

    # v4 pairs 1-to-1 with Q5_K_M / Q6_K / Q8_0
    draft_q6 = file("v4-Q6_K")
    q_v4 = native.WorkerQwen(file("4b-live-v1-Q6_K"), srv, 3000, backend="vulkan",
                             speculative="eagle3_v4", eagle3_v4_path=draft_q6)
    plan_v4 = q_v4._resolve_native_plan()
    assert plan_v4 is not None and plan_v4.speculative == "eagle3_v4" and plan_v4.draft_path == draft_q6
    assert native.DRAFT_LIMITS["eagle3_v4"] == 2

    # v5 on Q5_K_M never loads a draft (not available for Q5_K_M)
    q_no_v5 = native.WorkerQwen(file("4b-live-v1-Q5_K_M"), srv, 3000, backend="vulkan",
                                speculative="eagle3_v5", eagle3_v5_path=file("v5-Q4_K_M"))
    plan_no_v5 = q_no_v5._resolve_native_plan()
    assert plan_no_v5 is not None and plan_no_v5.speculative == "none" and plan_no_v5.draft_path is None

    # Cross-vocab mismatch (4b + v5, or 4b-live-v1 + v3) never loads a mismatched draft
    q_4b_v5 = native.WorkerQwen(file("4b-Q4_K_M"), srv, 3000, backend="vulkan",
                                speculative="eagle3_v5", eagle3_v5_path=file("v5-Q4_K_M"))
    plan_4b_v5 = q_4b_v5._resolve_native_plan()
    assert plan_4b_v5 is not None and plan_4b_v5.speculative == "none" and plan_4b_v5.draft_path is None

    q_sing_v3 = native.WorkerQwen(file("4b-live-v1-Q4_K_M"), srv, 3000, backend="vulkan",
                                  speculative="eagle3_v3", eagle3_v3_path=file("v3-4b"))
    plan_sing_v3 = q_sing_v3._resolve_native_plan()
    assert plan_sing_v3 is not None and plan_sing_v3.speculative == "none" and plan_sing_v3.draft_path is None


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
