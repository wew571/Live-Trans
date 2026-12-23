"""Repeatable opt-in local inference benchmark; never modifies app settings.

Run from the repo root: py -3.12 scripts/benchmark_translation_quality.py --engine qwen --model 4b
Output JSON contains source and translation text; keep it local when using private dialogue.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAMPLES = (
    "明日の朝はみんなと一緒に東京へ行きます。",
    "明日の朝はみんなと一緒に東京へ行きません。",
    "切符は三枚で足りますか？",
    "いいえ、四枚必要です。",
    "それなら、駅で買いましょう。",
    "I can meet you at the station tomorrow.",
    "I can't meet you at the station tomorrow.",
    "Please wait here. I will come back soon.",
    "You don't have to come if you're tired.",
    "I'm not saying that I don't want to help.",
    "走りたくないわけじゃない。ただ、少し考える時間がほしい。",
    "姉に電話したのは私ではありません。",
    "The price has changed from 30 to 35 dollars.",
    "Do not turn off the power.",
    "Thank you, Alice.",
    "お疲れさまでした。また明日。",
)


def summary(values):
    ordered = sorted(values)
    return {
        "mean": round(statistics.mean(ordered), 3),
        "p50": round(statistics.median(ordered), 3),
        "p95": round(ordered[math.ceil(len(ordered) * .95) - 1], 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("qwen", "pivot", "onnx"), default="qwen")
    parser.add_argument("--model", default="4b")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    from core.settings.ocr_settings import OCRSettings
    from core.translation.live_qwen import QwenTranslator
    from core.setup.setup_models import (
        qwen_model_path, qwen_server_path, qwen_eagle3_v3_path,
    )

    settings = OCRSettings.load(ROOT)
    translator = None
    cold_start = perf_counter()
    if args.engine == "qwen":
        translator = QwenTranslator(
            qwen_model_path(ROOT, args.model, settings.qwen_quant),
            qwen_server_path(ROOT), settings.qwen_context,
            rules=settings.qwen_rule.text if settings.qwen_rule else "",
            temperature=0, backend="vulkan", thinking=False,
            eagle3_v3_path=qwen_eagle3_v3_path(ROOT, args.model),
            speculative="eagle3_v3" if args.model == "4b" else "none",
        )
        translate = None
    else:
        from core.translation.live_inference_worker import _bootstrap_sys_path
        _bootstrap_sys_path(ROOT)
        from core.translation.live_translator import load_translator
        translate = load_translator(direct_japanese=args.engine == "onnx")
    rows = []
    try:
        for run in range(args.repeats):
            history = deque(maxlen=2)
            for idx, source in enumerate(("こんにちは。", "Good morning.") + SAMPLES):
                start = perf_counter()
                first = []
                if translator:
                    output = translator.translate_contextual(
                        source, role="dialogue", speaker="", rules="",
                        history=tuple(history),
                        on_delta=lambda _: first.append(perf_counter()) if not first else None,
                    )
                    timings = translator.last_timings
                else:
                    output = translate([source])[0]
                    timings = None
                end = perf_counter()
                if idx == 0 and run == 0:
                    startup_ms = (end - cold_start) * 1000
                if idx < 2:
                    continue
                rows.append({
                    "run": run, "source": source, "translation": output,
                    "wall_ms": (end - start) * 1000,
                    "ttft_ms": (first[0] - start) * 1000 if first else None,
                    "timings": timings,
                })
                history.append(("", source, output))
        config = {
            "samples": len(SAMPLES), "repeats": args.repeats, "warmup_per_repeat": 2,
            "percentile": "nearest rank", "timing_scope": "engine only, no capture/OCR/IPC/render",
        }
        if translator:
            config.update(
                context=settings.qwen_context, temperature=0, history_turns=2,
                quant=settings.qwen_quant, backend="vulkan",
                rules=settings.qwen_rule.text if settings.qwen_rule else "",
            )
        else:
            config.update(history_turns=0, batch_size=1, backend="auto (device not instrumented)")
        result = {
            "engine": args.engine, "model": args.model if translator else args.engine,
            "config": config,
            "startup_and_first_ms": round(startup_ms, 3),
            "wall_ms": summary([r["wall_ms"] for r in rows]),
            "rows": rows,
        }
        if translator:
            result["ttft_ms"] = summary([r["ttft_ms"] for r in rows])
            result["active_speculative"] = translator.active_speculative
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        if translator:
            translator.close()


if __name__ == "__main__":
    main()
