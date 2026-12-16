"""Isolated b13024 Vulkan benchmark adapter, greedy text streaming only."""
import codecs
import ctypes as C
import hashlib
import os
from pathlib import Path
from time import perf_counter

from core.translation.live_qwen import QwenTranslator, QwenCancelledError, _llama_cpu_threads

EMIT = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_int)
INTS = C.POINTER(C.c_int)


class Native(QwenTranslator):
    session = None
    bridge = Path(__file__).resolve().parents[2] / "outputs/native7/bridge_v2.dll"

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
        self.ggml.ggml_backend_load_all_from_path(str(runtime).encode())
        lib = self.lib = C.CDLL(str(self.bridge))
        lib.start_session.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_char_p]
        lib.start_session.restype = C.c_void_p
        lib.end_session.argtypes = [C.c_void_p]
        lib.end_session.restype = None
        lib.encode.argtypes = [C.c_void_p, C.c_char_p, C.c_int, INTS, C.c_int]
        lib.generate.argtypes = [C.c_void_p, INTS, C.c_int, C.c_int, EMIT, INTS,
                                 C.POINTER(C.c_double), C.c_int, INTS, INTS, INTS]
        draft = str(self._eagle3_v3_path).encode() if self._speculative == "eagle3_v3" else None
        self.session = lib.start_session(str(self._model_path).encode(), _llama_cpu_threads(),
                                         self._context_size, draft)
        if not self.session:
            raise RuntimeError("Native model/context initialization failed")
        self.active_speculative = draft is not None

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
            raise ValueError("Invalid or oversized input")
        return ids[:n]

    def tokens(self, payload):
        system, user = payload["messages"]
        assert system["role"] == "system" and user["role"] == "user"
        prefix = "<|im_start|>system\n" + system["content"] + "<|im_end|>\n"
        if getattr(self, "prefix", None) != prefix:
            self.prefix_n = len(self.encode(prefix))
            self.prefix = prefix
        return self.encode(prefix + "<|im_start|>user\n" + user["content"] +
                           "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def _request_stream(self, endpoint, payload, *, cancel_event, on_chunk):
        self.sent = perf_counter() * 1000
        self.payload = payload
        assert payload["temperature"] == 0 and not self._thinking
        ids = self.tokens(payload)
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
                                  stopped, prefill, self.prefix_n, cached, proposed, accepted)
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
                                  predicted_ms=elapsed-prefill.value)})
