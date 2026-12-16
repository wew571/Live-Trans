"""Extra diagnostics outside the latency runs. Requires psutil and nvidia-smi."""
import gc
import json
import subprocess
import sys
import time
from threading import Event
from http.client import HTTPConnection, HTTPResponse
from unittest.mock import patch

import psutil

from run import CTX, DRAFT, MODEL, RT, SAMPLES, Server, ms, translate
from core.translation.live_qwen import QwenCancelledError
from native import Native
from report import pair


def memory(label):
    vram = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
    ], text=True).strip()
    print(label, "RSS MiB", round(psutil.Process().memory_info().rss / 2**20), "GPU MiB", vram)


def check_draft(q):
    # Cancel after the first verification batch, then retry from the prefix.
    source = SAMPLES[20]
    partials = []
    answer = translate(q, source, partials.append)
    assert partials[-1] == answer and all(answer.startswith(p) for p in partials)
    assert q.last_timings["draft_n"] > q.last_timings["draft_n_accepted"] > 0
    messages = q.payload["messages"]
    cancel = Event()
    seen = []

    def stop(text):
        seen.append(text)
        if len(seen) == 3:
            cancel.set()

    try:
        translate(q, source, stop, cancel)
        raise AssertionError("Cancellation ignored")
    except QwenCancelledError:
        assert seen == partials[:3]

    for limit in (2, 3, 4):
        response = q._complete(messages, limit, on_delta=lambda _: None)
        assert response["choices"][0]["finish_reason"] == "length"
        assert response["timings"]["predicted_n"] == limit
    changed = [dict(messages[0], content=messages[0]["content"] + "\nUse Vietnamese."), messages[1]]
    for prompt, hit in ((changed, False), (changed, True), (messages, False)):
        result = q._complete(prompt, 64, on_delta=lambda _: None)
        assert bool(result["timings"]["cache_n"]) == hit
    assert translate(q, source, lambda _: None) == answer
    prefix = q.prefix_n
    previous = q.tokens(q.payload)
    # Reuse only a complete token prefix, never an approximate match.
    history = messages + [{"role": "assistant", "content": answer}]
    follow = {"role": "user", "content": "Lời thoại:\nWhere are you?"}
    result = q._complete(history + [follow], 64, on_delta=lambda _: None)
    assert result["timings"]["cache_n"] >= len(previous)
    edited = history[:-1] + [{"role": "assistant", "content": "Không."}]
    result = q._complete(edited + [follow], 64, on_delta=lambda _: None)
    assert result["timings"]["cache_n"] == prefix
    assert translate(q, source, lambda _: None) == answer
    assert q.last_timings["cache_n"] == prefix
    print("Verified rejection, cancellation, limits, prefix invalidation and recovery")


def lifecycle(combined=False):
    q = Native(MODEL, RT / "llama-server.exe", CTX, temperature=0, backend="vulkan",
               speculative="eagle3_v3" if combined else "none", eagle3_v3_path=DRAFT)
    memory("before")
    answers = []
    for _ in range(3):
        try:
            answers.append(translate(q, SAMPLES[0], lambda _: None))
            assert q.last_timings["cache_n"] == 0
            if combined:
                check_draft(q)
            memory("loaded")
        finally:
            q.close()
        gc.collect()
        time.sleep(1)
        memory("closed")
    assert len(set(answers)) == 1


def transport():
    q = Server(MODEL, RT / "llama-server.exe", CTX, temperature=0, backend="vulkan")
    try:
        for text in SAMPLES[:3]:
            translate(q, text, lambda _: None)
        metrics = {key: [] for key in ("encode", "send", "headers", "readline", "json")}
        for text in SAMPLES[3:]:
            elapsed = dict.fromkeys(metrics, 0)

            def timed(name, func):
                def wrapped(*args, **kwargs):
                    begin = ms()
                    result = func(*args, **kwargs)
                    elapsed[name] += ms() - begin
                    return result
                return wrapped

            with (patch.object(HTTPConnection, "request", timed("send", HTTPConnection.request)),
                  patch.object(HTTPConnection, "getresponse", timed("headers", HTTPConnection.getresponse)),
                  patch.object(HTTPResponse, "readline", timed("readline", HTTPResponse.readline)),
                  patch.object(json, "loads", timed("json", json.loads))):
                translate(q, text, lambda _: None)
            timed("encode", lambda: json.dumps(q.payload, ensure_ascii=False).encode("utf8"))()
            for key in metrics:
                metrics[key].append(elapsed[key])
        for key, values in metrics.items():
            print(key, pair(values))
        q._close_connection()
        print("reconnect", translate(q, SAMPLES[0], lambda _: None))
    finally:
        q.close()


if __name__ == "__main__":
    if "--combined" in sys.argv:
        lifecycle(combined=True)
    else:
        transport()
        lifecycle()
