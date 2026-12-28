"""b13024 Vulkan/CUDA bindings. Loaded only in the dedicated Qwen process."""
import codecs
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from core.translation.live_qwen import (
    QwenTranslator, QwenCancelledError, QwenContextLimitError, _file_mib, _llama_cpu_threads,
    _EAGLE3_V1_DRAFT_N_MAX, _EAGLE3_V2_DRAFT_N_MAX, _EAGLE3_V3_DRAFT_N_MAX,
    _EAGLE3_V4_DRAFT_N_MAX, _EAGLE3_V5_DRAFT_N_MAX,
)

BRIDGE_ABI = 7
VULKAN_LLAMA_SHA256 = "573583a4efdd7c247123536a96f481e6652786243662066a912c6e5344b4b26c"
_CUDA_REQUIRED_MANIFEST_FILES = ("llama.dll", "ggml-cuda.dll", "cudart64_12.dll")
DRAFT_LIMITS = {
    "none": 0,
    "eagle3_v1": _EAGLE3_V1_DRAFT_N_MAX,
    "eagle3_v2": _EAGLE3_V2_DRAFT_N_MAX,
    "eagle3_v3": _EAGLE3_V3_DRAFT_N_MAX,
    "eagle3_v4": _EAGLE3_V4_DRAFT_N_MAX,
    "eagle3_v5": _EAGLE3_V5_DRAFT_N_MAX,
}

EMIT = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_int)
INTS = C.POINTER(C.c_int)


class Sampling(C.Structure):
    _fields_ = [("temperature", C.c_float), ("top_k", C.c_int), ("top_p", C.c_float),
                ("min_p", C.c_float), ("repeat", C.c_float)]


def estimate_native_vram_mib(
    model_mib: float, draft_mib: float, context_size: int, *, backend: str = "vulkan", kv_q8: bool = False,
) -> float:
    """Estimate conservative free VRAM (MiB) needed for full GPU offload without spilling to Shared RAM."""
    base_headroom = 800.0 if backend == "cuda" else 600.0
    extra_ctx = max(0, int(context_size) - 3000)
    if model_mib <= 4500.0:
        ctx_per_1k = 60.0
    elif model_mib <= 10000.0:
        ctx_per_1k = 100.0
    else:
        ctx_per_1k = 160.0
    if kv_q8:
        ctx_per_1k *= 0.65
    return model_mib + draft_mib + base_headroom + (extra_ctx / 1000.0) * ctx_per_1k


def _verify_b13024_runtime(runtime: Path, backend: str) -> None:
    """Verify the runtime directory matches the pinned llama.cpp b13024 ABI."""
    llama_dll = runtime / "llama.dll"
    if not llama_dll.is_file():
        raise RuntimeError(f"Missing llama.dll in {runtime}")
    if backend == "vulkan":
        if hashlib.sha256(llama_dll.read_bytes()).hexdigest() != VULKAN_LLAMA_SHA256:
            raise RuntimeError("Expected b13024 Vulkan llama.dll")
        return
    if backend == "cuda":
        if runtime.name != "b13024-cuda":
            raise RuntimeError("Expected b13024 CUDA runtime directory")
        manifest_path = runtime / "installed.json"
        if not manifest_path.is_file():
            raise RuntimeError("Missing b13024 CUDA runtime manifest")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError("Invalid b13024 CUDA runtime manifest") from exc
        if not isinstance(manifest, dict):
            raise RuntimeError("Invalid b13024 CUDA runtime manifest")
        for filename in _CUDA_REQUIRED_MANIFEST_FILES:
            expected_size = manifest.get(filename)
            path = runtime / filename
            if type(expected_size) is not int or not path.is_file() or path.stat().st_size != expected_size:
                raise RuntimeError(f"b13024 CUDA runtime verification failed for {filename}")
        return
    raise RuntimeError(f"Unsupported native backend: {backend}")


def _ggml_gpu_vram_mib(ggml, ggml_base=None) -> tuple[int, int] | None:
    """Query free/total VRAM (MiB) of the largest GPU/iGPU device via ggml.dll + ggml-base.dll."""
    base = ggml if ggml_base is None else ggml_base
    try:
        dev_count = ggml.ggml_backend_dev_count
        dev_get = ggml.ggml_backend_dev_get
        dev_type = base.ggml_backend_dev_type
        dev_memory = base.ggml_backend_dev_memory
    except AttributeError:
        return None
    if isinstance(dev_count, C._CFuncPtr):
        dev_count.argtypes = []
        dev_count.restype = C.c_size_t
    if isinstance(dev_get, C._CFuncPtr):
        dev_get.argtypes = [C.c_size_t]
        dev_get.restype = C.c_void_p
    if isinstance(dev_type, C._CFuncPtr):
        dev_type.argtypes = [C.c_void_p]
        dev_type.restype = C.c_int
    if isinstance(dev_memory, C._CFuncPtr):
        dev_memory.argtypes = [C.c_void_p, C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
        dev_memory.restype = None
    best: tuple[int, int] | None = None
    for index in range(int(dev_count())):
        dev = dev_get(index)
        if not dev:
            continue
        # GGML_BACKEND_DEVICE_TYPE_GPU = 1, GGML_BACKEND_DEVICE_TYPE_IGPU = 2
        if int(dev_type(dev)) not in (1, 2):
            continue
        free_b, total_b = C.c_size_t(0), C.c_size_t(0)
        dev_memory(dev, C.byref(free_b), C.byref(total_b))
        total_mib = int(total_b.value // (1024 * 1024))
        free_mib = int(free_b.value // (1024 * 1024))
        if total_mib > 0 and (best is None or total_mib > best[1]):
            best = (max(0, free_mib), total_mib)
    return best


def _native_path_bytes(path: Path) -> bytes:
    """Return an OS-safe path for C APIs, preferring 8.3 short paths for non-ASCII Windows paths."""
    text = str(path)
    if os.name == "nt" and not text.isascii():
        try:
            kernel32 = C.WinDLL("kernel32", use_last_error=True)
            get_short = kernel32.GetShortPathNameW
            get_short.argtypes = [C.c_wchar_p, C.c_wchar_p, C.c_uint32]
            get_short.restype = C.c_uint32
            needed = get_short(text, None, 0)
            if needed > 0:
                buf = C.create_unicode_buffer(needed)
                written = get_short(text, buf, needed)
                if 0 < written < needed:
                    text = buf.value
        except (AttributeError, OSError):
            pass
    return text.encode("utf-8")


def render_chat(messages):
    """Mirror _QWEN_NO_THINK_CHAT_TEMPLATE, including past assistant turns."""
    assistant = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    parts = []
    for message in messages:
        role, content = message["role"], message["content"]
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError("Native Qwen requires text chat")
        start = assistant if role == "assistant" else f"<|im_start|>{role}\n"
        parts.append(start + content + "<|im_end|>\n")
    return parts[0], "".join(parts) + assistant


class Native(QwenTranslator):
    session = None
    bridge = Path(__file__).with_name(f"qwen_bridge_v{BRIDGE_ABI}.dll")

    def __init__(self, *args, flash_attn: bool = False, kv_q8: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self._flash_attn = bool(flash_attn)
        self._kv_q8 = bool(kv_q8)

    def _start(self):
        if self.session:
            return
        runtime = self._server_path.parent
        _verify_b13024_runtime(runtime, self._backend)
        self.search = os.add_dll_directory(str(runtime))
        self.ggml = C.CDLL(str(runtime / "ggml.dll"))
        self.ggml_base = C.CDLL(str(runtime / "ggml-base.dll"))
        self.ggml.ggml_backend_load_all_from_path.argtypes = [C.c_char_p]
        self.ggml.ggml_backend_load_all_from_path.restype = None
        self.ggml.ggml_backend_load_all_from_path(_native_path_bytes(runtime))
        limit = DRAFT_LIMITS[self._speculative]
        draft = getattr(self, f"_{self._speculative}_path") if limit else None
        gpu_vram = _ggml_gpu_vram_mib(self.ggml, self.ggml_base)
        if gpu_vram is None:
            raise RuntimeError("No GPU device available for native Qwen")
        need_mib = estimate_native_vram_mib(
            _file_mib(self._model_path), _file_mib(draft), self._context_size,
            backend=self._backend, kv_q8=self._kv_q8,
        )
        if gpu_vram[0] < need_mib:
            raise RuntimeError(f"Insufficient GPU VRAM ({gpu_vram[0]} MiB free < {need_mib:.0f} MiB required)")
        lib = self.lib = C.CDLL(str(self.bridge))
        if lib.qwen_bridge_abi() != BRIDGE_ABI:
            raise RuntimeError("Incompatible Qwen bridge")
        lib.start_session.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_char_p, C.c_int, C.c_int, C.c_int]
        lib.start_session.restype = C.c_void_p
        lib.end_session.argtypes = [C.c_void_p]
        lib.end_session.restype = None
        lib.abort_session.argtypes = [C.c_void_p]
        lib.abort_session.restype = None
        lib.clear_abort.argtypes = [C.c_void_p]
        lib.clear_abort.restype = None
        lib.encode.argtypes = [C.c_void_p, C.c_char_p, C.c_int, INTS, C.c_int]
        lib.generate.argtypes = [C.c_void_p, INTS, C.c_int, C.c_int, EMIT, INTS,
                                 C.POINTER(C.c_double), C.c_int, INTS, INTS, INTS, C.POINTER(Sampling), C.c_int]
        self.session = lib.start_session(
            _native_path_bytes(self._model_path), _llama_cpu_threads(), self._context_size,
            _native_path_bytes(draft) if draft else None, limit,
            int(self._flash_attn), int(self._kv_q8),
        )
        if not self.session:
            raise RuntimeError("Native model/context initialization failed")
        self.active_backend = self._backend
        self.active_speculative = draft is not None

    def abort(self):
        if self.session:
            self.lib.abort_session(self.session)

    def clear_abort(self):
        if self.session:
            self.lib.clear_abort(self.session)

    def close(self):
        if self.session:
            self.lib.end_session(self.session)
            self.session = None
        if getattr(self, "search", None):
            self.search.close()
            self.search = None

    def encode(self, text):
        raw = text.encode()
        ids = (C.c_int * self._context_size)()
        n = self.lib.encode(self.session, raw, len(raw), ids, len(ids))
        if n <= 0:
            raise QwenContextLimitError("Qwen prompt exceeds context")
        return ids[:n]

    def tokens(self, payload):
        prefix, prompt = render_chat(payload["messages"])
        if getattr(self, "prefix", None) != prefix:
            self.prefix_n = len(self.encode(prefix))
            self.prefix = prefix
        return self.encode(prompt)

    def _request_stream(self, endpoint, payload, *, cancel_event, on_chunk, ephemeral: bool = False):
        self.sent = perf_counter() * 1000
        self.payload = payload
        if self._thinking or "response_format" in payload:
            raise ValueError("Only plain text is supported")
        params = Sampling(payload["temperature"], payload.get("top_k", 0), payload.get("top_p", 1),
                          payload.get("min_p", 0), payload.get("repeat_penalty", 1))
        ids = self.tokens(payload)
        if len(ids) + payload["max_tokens"] > self._context_size:
            raise QwenContextLimitError("Qwen prompt and output exceed context")
        decoder = codecs.getincrementaldecoder("utf8")()
        errors = []

        @EMIT
        def emit(ptr, size):
            try:
                if cancel_event.is_set():
                    return 0
                text = decoder.decode(C.string_at(ptr, size))
                if text:
                    on_chunk({"choices": [{"delta": {"content": text}}]})
                return int(not cancel_event.is_set())
            except BaseException as exc:
                errors.append(exc)
                return 0

        stopped, cached, prefill = C.c_int(), C.c_int(), C.c_double()
        proposed, accepted = C.c_int(), C.c_int()
        buf = (C.c_int * len(ids))(*ids)
        begin = perf_counter()
        count = self.lib.generate(self.session, buf, len(ids), payload["max_tokens"], emit,
                                  stopped, prefill, self.prefix_n, cached, proposed, accepted, params,
                                  int(bool(ephemeral)))
        elapsed = (perf_counter() - begin) * 1000
        if errors:
            raise errors[0]
        if count == 0 or cancel_event.is_set():
            raise QwenCancelledError("Cancelled")
        if count < 0:
            raise RuntimeError(f"Native decode failed ({count})")
        if stopped.value:
            decoder.decode(b"", final=True)
        on_chunk({"choices": [{"delta": {}, "finish_reason": "stop" if stopped.value else "length"}],
                  "usage": {"total_tokens": len(ids) + count},
                  "timings": dict(cache_n=cached.value, prompt_n=len(ids)-cached.value,
                                  draft_n=proposed.value, draft_n_accepted=accepted.value,
                                  prompt_ms=prefill.value, predicted_n=count,
                                  predicted_ms=elapsed-prefill.value,
                                  predicted_per_second=1000*(count-1)/max(elapsed-prefill.value, 0.001))})
