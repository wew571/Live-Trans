"""b13024 Vulkan bindings. Loaded only in the dedicated Qwen process."""
import codecs
import ctypes as C
import hashlib
import os
from pathlib import Path
from time import perf_counter

from core.translation.live_qwen import (
    QwenTranslator, QwenCancelledError, QwenContextLimitError, _llama_cpu_threads,
    _EAGLE3_V1_DRAFT_N_MAX, _EAGLE3_V2_DRAFT_N_MAX, _EAGLE3_V3_DRAFT_N_MAX,
)

BRIDGE_ABI = 5
DRAFT_LIMITS = {"none": 0, "eagle3_v1": _EAGLE3_V1_DRAFT_N_MAX,
                "eagle3_v2": _EAGLE3_V2_DRAFT_N_MAX, "eagle3_v3": _EAGLE3_V3_DRAFT_N_MAX}

EMIT = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_int)
INTS = C.POINTER(C.c_int)


class Sampling(C.Structure):
    _fields_ = [("temperature", C.c_float), ("top_k", C.c_int), ("top_p", C.c_float),
                ("min_p", C.c_float), ("repeat", C.c_float)]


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

    def _start(self):
        if self.session:
            return
        runtime = self._server_path.parent
        if hashlib.sha256((runtime / "llama.dll").read_bytes()).hexdigest() != (
            "573583a4efdd7c247123536a96f481e6652786243662066a912c6e5344b4b26c"
        ):
            raise RuntimeError("Expected b13024 Vulkan llama.dll")
        self.search = os.add_dll_directory(str(runtime))
        self.ggml = C.CDLL(str(runtime / "ggml.dll"))
        self.ggml.ggml_backend_load_all_from_path.argtypes = [C.c_char_p]
        self.ggml.ggml_backend_load_all_from_path.restype = None
        self.ggml.ggml_backend_load_all_from_path(_native_path_bytes(runtime))
        lib = self.lib = C.CDLL(str(self.bridge))
        if lib.qwen_bridge_abi() != BRIDGE_ABI:
            raise RuntimeError("Incompatible Qwen bridge")
        lib.start_session.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_char_p, C.c_int]
        lib.start_session.restype = C.c_void_p
        lib.end_session.argtypes = [C.c_void_p]
        lib.end_session.restype = None
        lib.abort_session.argtypes = [C.c_void_p]
        lib.abort_session.restype = None
        lib.clear_abort.argtypes = [C.c_void_p]
        lib.clear_abort.restype = None
        lib.encode.argtypes = [C.c_void_p, C.c_char_p, C.c_int, INTS, C.c_int]
        lib.generate.argtypes = [C.c_void_p, INTS, C.c_int, C.c_int, EMIT, INTS,
                                 C.POINTER(C.c_double), C.c_int, INTS, INTS, INTS, C.POINTER(Sampling)]
        limit = DRAFT_LIMITS[self._speculative]
        draft = getattr(self, f"_{self._speculative}_path") if limit else None
        self.session = lib.start_session(
            _native_path_bytes(self._model_path), _llama_cpu_threads(), self._context_size,
            _native_path_bytes(draft) if draft else None, limit,
        )
        if not self.session:
            raise RuntimeError("Native model/context initialization failed")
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

    def _request_stream(self, endpoint, payload, *, cancel_event, on_chunk):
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
                                  stopped, prefill, self.prefix_n, cached, proposed, accepted, params)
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
