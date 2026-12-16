"""Instrumentation in the private Vision benchmark worker only."""
import http.client
import json
import os
from pathlib import Path
from common import ms
from core.translation import live_inference_worker as worker, live_qwen as q
import cv2

stats = {}
request = http.client.HTTPConnection.request
encode = cv2.imencode
b64 = q.b64encode
translate = q.QwenTranslator.translate_image


def timed_request(self, method, url, *args, **kwargs):
    if method != "POST" or not url.endswith("chat/completions"):
        return request(self, method, url, *args, **kwargs)
    t = ms()
    result = request(self, method, url, *args, **kwargs)
    stats["send"] += ms()-t
    stats["posts"] += 1
    return result


class Json:
    def __getattr__(self, name):
        return getattr(json, name)

    def dumps(self, obj, **kwargs):
        t = ms()
        result = json.dumps(obj, **kwargs)
        if isinstance(obj, dict) and "messages" in obj:
            stats["json"] += ms()-t
        return result


def timed_png(ext, frame, params):
    options = [] if os.environ["A2_CODEC"] == "default" else params
    t = ms()
    ok, buf = encode(ext, frame, options)
    stats.update(png=ms()-t, png_bytes=len(buf))
    return ok, buf


def timed_b64(data):
    t = ms()
    result = b64(data)
    stats["base64"] = ms()-t
    return result


def timed_translate(self, frame, **kwargs):
    stats.clear()
    stats.update(send=0, posts=0, json=0)
    t = ms()
    result = translate(self, frame, **kwargs)
    stats["worker"] = ms()-t
    timings = self.last_timings or {}
    for key in ("prompt_ms", "predicted_ms", "prompt_n", "predicted_n"):
        stats[key] = timings.get(key)
    with Path(os.environ["A2_LOG"]).open("a", encoding="utf8") as f:
        print(json.dumps(stats), file=f)
    return result


if __name__ == "__main__":
    import functools
    q.QwenTranslator.translate_image = functools.wraps(translate)(timed_translate)
    http.client.HTTPConnection.request = timed_request
    q.json = Json()
    cv2.imencode = timed_png
    q.b64encode = timed_b64
    worker.main()
