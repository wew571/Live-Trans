"""Replay installed models through the live client without editing saved settings."""
from math import ceil
from time import perf_counter
import json
import os
import subprocess
import sys

from live import ROOT, LINES, OCRSettings, LiveModelClient

CASES = ["4v1", "4v2", "5v1", "5v2", "5v3", "5none",
         "vision", "fast", "5vision", "5fast", "pivot", "pivot_unique"]
OUTPUT = ROOT / "outputs/native7"


def frame(text):
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np
    im = Image.new("RGB", (960, 160), (26, 30, 50))
    ImageDraw.Draw(im).text((40, 52), text, font=ImageFont.truetype("arial.ttf", 38), fill="white")
    return np.ascontiguousarray(np.asarray(im)[:, :, ::-1])


def replay(case, label):
    vision = case.endswith(("vision", "fast"))
    spec = "eagle3_" + case[1:] if not vision and case[1:2] == "v" else "none"
    settings = OCRSettings(flow="pivot" if case.startswith("pivot") else "direct",
                           qwen_context=2500, qwen_backend="vulkan", qwen_temperature=0,
                           qwen_quant="UD-Q5_K_XL" if case.startswith("5") else "Q4_K_M",
                           qwen_speculative=spec, qwen_vision=vision, qwen_vision_fast=case.endswith("fast"))
    inputs = [frame(x) for x in LINES[::2]] if vision else LINES
    if case == "pivot":
        inputs = [list(LINES[i:i+2])*4 for i in range(0, 14, 2)] * 3
    if case == "pivot_unique":
        inputs = [list(LINES[i:i+4]) for i in range(12)] * 2
    client = LiveModelClient(ocr_settings=settings)
    rows = []
    try:
        cold = perf_counter()
        for i, item in enumerate(inputs):
            ticks = []
            start = perf_counter()
            if case.startswith("pivot"):
                result = client.translate(item)
            else:
                fn = client.translate_image if vision else client.translate_contextual
                result = fn(item, role="dialogue", speaker="", rules="", history=(),
                            on_partial=lambda *_: ticks.append(perf_counter()))
            end = perf_counter()
            if not vision and not case.startswith("pivot"):
                expected = "http" if label.startswith("before") else (
                    "cpp" if spec == "none" else "cpp-eagle3")
                if client.last_qwen_engine != expected:
                    raise RuntimeError(f"{case} expected {expected}, got {client.last_qwen_engine}")
            rows.append(dict(total=(end-start)*1000, first=(ticks[0]-start)*1000 if ticks else None,
                             result=result, engine=client.last_qwen_engine, tokens=client.last_token_count))
            if not i:
                used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                                "--format=csv,noheader,nounits"], text=True).strip()
                print(case, label, "cold", round(end-cold, 2), client.last_qwen_engine,
                      "GPU MiB", used, flush=True)
    finally:
        client.close()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / f"{case}-{label}.json").write_text(json.dumps(rows, ensure_ascii=False), "utf8")
    print(case, label, stats(rows), flush=True)


def stats(rows):
    values = []
    for key in ("first", "total"):
        times = sorted(row[key] for row in rows[2:] if row[key] is not None)
        if times:
            values.append([round(times[ceil(len(times)*p)-1], 1) for p in (.5, .95)])
    return values


if __name__ == "__main__":
    label = sys.argv[1]
    if label.startswith("before"):
        os.environ["LIVE_QWEN_NATIVE"] = "0"
        os.environ["LIVE_CT2_COMPACT"] = "0"
    else:
        os.environ["LIVE_QWEN_NATIVE"] = "1"
        os.environ["LIVE_CT2_COMPACT"] = "1"
    for case in sys.argv[2:] or CASES:
        replay(case, label)
