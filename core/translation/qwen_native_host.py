"""Isolated subprocess host for native Qwen C++ inference on Windows."""

from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path
from queue import Queue
import sys
from threading import Event, Lock, Thread

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.translation.live_models import read_packet, write_packet
from core.translation.live_qwen import QwenCancelledError, QwenContextLimitError
from core.translation.qwen_dll import Native


def serve(input_stream, output_stream, *, native_cls=Native) -> None:
    write_lock = Lock()
    state_lock = Lock()
    work_queue: Queue = Queue()
    cancelled_ids: set[int] = set()
    active_id: int | None = None
    active_cancel: Event | None = None
    translator = None

    def send(message: dict) -> None:
        with write_lock:
            write_packet(output_stream, message)

    try:
        first = read_packet(input_stream)
        if first is None:
            return
        init, _ = first
        if init.get("op") != "init":
            raise ValueError("Expected init packet")
        spec = init["speculative"]
        draft = Path(init["draft"]) if init.get("draft") else None
        backend = init.get("backend", "vulkan")
        translator = native_cls(
            Path(init["model"]),
            Path(init["server"]),
            int(init["context"]),
            backend=backend,
            speculative=spec,
            flash_attn=bool(init.get("flash_attn", False)),
            kv_q8=bool(init.get("kv_q8", False)),
            **({f"{spec}_path": draft} if draft is not None else {}),
        )
        translator._start()
        send({"kind": "ready"})

        def read_commands() -> None:
            nonlocal active_id, active_cancel
            try:
                while (packet := read_packet(input_stream)) is not None:
                    req, _ = packet
                    op = req.get("op")
                    if op == "cancel":
                        rid = req.get("id")
                        if type(rid) is int:
                            with state_lock:
                                cancelled_ids.add(rid)
                                if active_id == rid:
                                    if active_cancel is not None:
                                        active_cancel.set()
                                    translator.abort()
                        continue
                    if op == "shutdown":
                        break
                    if op == "generate":
                        rid = req.get("id")
                        payload = req.get("payload")
                        ephemeral = bool(req.get("ephemeral", False))
                        if type(rid) is int and isinstance(payload, dict):
                            work_queue.put(("generate", rid, (payload, ephemeral)))
                            continue
                    work_queue.put(("error", None, "Unexpected native host command"))
                    return
            except (OSError, ValueError):
                pass
            finally:
                with state_lock:
                    if active_cancel is not None:
                        active_cancel.set()
                    if active_id is not None:
                        translator.abort()
                work_queue.put(("shutdown", None, None))

        reader = Thread(target=read_commands, name="Live-Qwen-C++-stdin", daemon=True)
        reader.start()

        while True:
            kind, rid, item = work_queue.get()
            if kind == "shutdown":
                break
            if kind == "error":
                send({"kind": "error", "data": str(item)})
                break
            payload, ephemeral = item
            with state_lock:
                if rid in cancelled_ids:
                    cancelled_ids.discard(rid)
                    send({"kind": "cancelled", "id": rid})
                    continue
                cancel_event = Event()
                active_id = rid
                active_cancel = cancel_event
                translator.clear_abort()
            try:
                extra_kwargs = {"ephemeral": True} if ephemeral else {}
                translator._request_stream(
                    "/v1/chat/completions",
                    payload,
                    cancel_event=cancel_event,
                    on_chunk=lambda chunk, req_id=rid: send({"kind": "chunk", "id": req_id, "data": chunk}),
                    **extra_kwargs,
                )
            except QwenCancelledError:
                send({"kind": "cancelled", "id": rid})
            except QwenContextLimitError:
                send({"kind": "context", "id": rid})
            else:
                send({"kind": "done", "id": rid})
            finally:
                with state_lock:
                    active_id = None
                    active_cancel = None
                    cancelled_ids.discard(rid)
    except (EOFError, BrokenPipeError, OSError):
        pass
    except Exception as exc:
        with suppress(OSError):
            send({"kind": "error", "data": type(exc).__name__ + ": " + str(exc)[:160]})
    finally:
        if translator is not None:
            translator.close()


def main() -> None:
    # Reserve stdout for framed binary packets and route native/C logs away from fd 1.
    output_fd = os.dup(sys.stdout.fileno())
    with os.fdopen(output_fd, "wb") as output_stream:
        if os.environ.get("LIVE_QWEN_NATIVE_DEBUG") and sys.stderr is not None:
            with suppress(OSError, ValueError):
                os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
                sys.stdout = sys.stderr
        else:
            with open(os.devnull, "wb") as sink:
                with suppress(OSError):
                    os.dup2(sink.fileno(), 1)
                with suppress(OSError):
                    os.dup2(sink.fileno(), 2)
        serve(sys.stdin.buffer, output_stream)


if __name__ == "__main__":
    main()
