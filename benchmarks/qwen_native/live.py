"""Replay text via LiveModelClient in separate workers. No settings edits."""
import os
import sys
from math import ceil
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.settings.ocr_settings import OCRSettings
from core.translation.live_models import LiveModelClient

LINES = (
    "Where are you?", "駅の前で待っています。", "Please wait for me.",
    "今日は行けません。", "I have to go to school.", "明日は何時に来ますか？",
    "I will be there at seven.", "ありがとう、助かったよ。", "Don't forget the tickets.",
    "一緒に帰りましょう。", "The train is late again.", "今日は寒いですね。",
    "I think we should go home.", "明日は学校に行きます。", "What did she say?",
)


def replay(settings, native):
    os.environ["LIVE_QWEN_NATIVE"] = str(int(native))
    client = LiveModelClient(ocr_settings=settings)
    history = []
    rows = []
    expected = "cpp-eagle3" if native else "http"
    try:
        cold = perf_counter()
        client.prepare()
        for index, line in enumerate(LINES):
            partials = []
            start = perf_counter()
            answer = client.translate_contextual(
                line, role="dialogue", rules="", speaker="", history=history[-7:],
                on_partial=lambda _: partials.append(perf_counter()))
            end = perf_counter()
            assert client.last_qwen_engine == expected, client.last_qwen_engine
            rows.append(((partials[0]-start)*1000, (end-start)*1000))
            print(expected, index, *(round(t) for t in rows[-1]), answer, flush=True)
            if index == 0:
                print("Cold through first result (s)", round(end-cold, 2))
            history.append(("", line, answer))
        client.set_qwen_temperature(0)
        assert len(client.translate(["Hello there!", "元気ですか？"])) == 2
        return rows[3:]
    finally:
        client.close()


if __name__ == "__main__":
    settings = OCRSettings.load(ROOT)
    print(settings.qwen_model, settings.qwen_quant, settings.qwen_temperature,
          settings.qwen_context, settings.qwen_backend, settings.qwen_speculative)
    samples = {False: [], True: []}
    for native in (False, True, True, False):
        samples[native].extend(replay(settings, native))
    for native, rows in samples.items():
        for name, data in zip(("first", "total"), zip(*rows)):
            print("DLL" if native else "HTTP", name, "p50/p95",
                  [round(sorted(data)[ceil(p*len(data))-1], 1) for p in (.5, .95)])
