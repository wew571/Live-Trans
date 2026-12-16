"""Extra diagnostics outside the latency runs. Requires psutil and nvidia-smi."""
import gc
import json
import subprocess
import time
from http.client import HTTPConnection, HTTPResponse
from unittest.mock import patch

import psutil

from run import CTX, MODEL, RT, SAMPLES, Server, ms, translate
from native import Native
from report import pair


def memory(label):
    vram = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
    ], text=True).strip()
    print(label, "RSS MiB", round(psutil.Process().memory_info().rss / 2**20), "GPU MiB", vram)


def lifecycle():
    q = Native(MODEL, RT / "llama-server.exe", CTX, temperature=0, backend="vulkan")
    memory("before")
    answers = []
    for _ in range(3):
        try:
            answers.append(translate(q, SAMPLES[0], lambda _: None))
            assert q.last_timings["cache_n"] == 0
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
    transport()
    lifecycle()
