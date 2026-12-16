"""Replay rendered lines through LiveTranslationSession. No live desktop access."""
import contextlib
import json
import os
from pathlib import Path
import sys
from threading import Event, Lock
from time import perf_counter as clock

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase1"
OUT.mkdir(exist_ok=True, parents=True)
paths = [str(ROOT / "models/live-runtime"), str(OUT / "cv410")]
sys.path[:0] = [*paths, str(ROOT)]
os.environ.update(LIVE_PYTHONPATH=os.pathsep.join(paths), MANGALENS_OCR_EP="cpu",
                  LIVE_TIMING_LOG="0", LIVE_TIMING_LOG_PATH="")
from PIL import Image, ImageDraw, ImageFont
import psutil
import subprocess
import numpy as np
import candidates
from core.live.live_translation import LiveTranslationSession
from core.ocr import live_ocr_gate
from core.settings.ocr_settings import OCRSettings
from core.translation import live_models

live_models._WORKER = Path(__file__).with_name("worker.py")
sentences="""Are you ready to leave?
今日はいい天気ですね。
We should go home now.
明日は学校に行きます。
Where did you find this book?
もう少し待ってください。
The train leaves at six.
彼女は昨日ここに来ました。
I forgot my umbrella.
一緒に映画を見ましょう。
Please open the window.
駅まで歩いて行きます。
There are three keys on the table.
今日は雨が降っています。
I will be back tomorrow.
私の名前は田中です。
This door is locked.
お腹が空きました。
The sky is so beautiful.
友達と公園で会います。
Can you hear my voice?
時間がありません。
We have to hurry.""".splitlines()

class Screen:
    def __init__(self, convert):
        self.convert = convert
        self.lock = Lock()

    def show(self, text, size):
        im = Image.new("RGBA", size, (28, 28, 28, 255))
        font = ImageFont.truetype("C:/Windows/Fonts/msgothic.ttc", 48)
        ImageDraw.Draw(im).text((90, size[1]-160), text, font=font, fill="white")
        a = np.asarray(im).copy()
        b = a.copy()
        if text != sentences[0]:
            b[18:42, 20:60, :3] ^= 31
        with self.lock:
            self.frames = a, b
            self.row = dict(ocr=0, model=0, ocr_calls=0, model_calls=0)
            return self.row

    def grab(self, region):
        with self.lock:
            first = "start" not in self.row
            t = clock()
            frame = self.convert(self.frames[0 if first else 1])
            if first:
                self.row.update(start=t, capture=(clock()-t)*1000)
            return frame


class Client(live_models.LiveModelClient):
    def _request(self, metadata, *args, **kwargs):
        key = {"ocr": "ocr", "translate": "model"}.get(metadata["op"])
        row = self.screen.row
        t = clock()
        if key == "ocr":
            row["pre"] = (t-row["start"])*1000
        result = super()._request(metadata, *args, **kwargs)
        if key:
            row[key] += (clock()-t)*1000
            row[key+"_calls"] += 1
        return result


def replay_dictionary(variant):
    from core.game import live_game_dictionary as game
    if variant == "base":
        game._INDEX_MIN_TERMS = sys.maxsize
    dictionary = game.GameDictionary()
    dictionary.replace([
        *(game.GameTerm("明日は" + chr(0x5000+i) + "大学", str(i), "dialogue") for i in range(500)),
        game.GameTerm("学校", "trường học", "dialogue"),
        game.GameTerm("train", "tàu", "dialogue"),
    ])
    return dictionary


def run(label, flow, size):
    variant = label.rstrip("0123456789")
    assert variant in ("base", "trial")
    stem = f"{label}-{flow}-{size[0]}"
    log = OUT / (stem + "-ocr.jsonl")
    log.write_text("", encoding="utf8")
    os.environ.update(PHASE1_LOG=str(log), PHASE1_VARIANT=variant)
    settings = OCRSettings(flow=flow, qwen_backend="vulkan", qwen_quant="Q4_K_M",
                           qwen_temperature=0.0, qwen_context=3000,
                           qwen_speculative="eagle3_v3", history_turns=0)
    client = Client(ocr_settings=settings)
    convert = candidates.baseline if variant == "base" else candidates.convert
    stage = os.environ.get("PHASE1_STAGE")
    if stage and (variant == "trial" or stage not in ("p0", "all")):
        from core.capture_pixels import capture_bgr
        convert = capture_bgr
    screen = client.screen = Screen(convert)
    event = Event()
    from core.game import live_game_dictionary as game
    threshold = game._INDEX_MIN_TERMS
    dictionary = replay_dictionary(variant) if stage == "p2" else None
    session = LiveTranslationSession(lambda: client, capture_factory=lambda: contextlib.nullcontext(screen),
                                     game_dictionary=dictionary, capture_fps=60, group_dialogue=True, history_turns=0, on_update=event.set)
    print(stem, "rust gate", bool(live_ocr_gate._native), flush=True)
    parent = psutil.Process()
    try:
        with (OUT / (stem + ".jsonl")).open("w", encoding="utf8") as f:
            for i, text in enumerate(sentences):
                row = screen.show(text, size)
                before = clock()
                cpu = parent.cpu_times()
                if not i:
                    session.start((0, 0, *size))
                while clock()-before < 90:
                    event.wait(.02)
                    event.clear()
                    u = session.poll()
                    if not u:
                        continue
                    if u.error:
                        raise RuntimeError(u.error)
                    if not u.lines:
                        continue
                    now = (clock()-row["start"])*1000
                    if u.is_partial:
                        row.setdefault("first", now)
                        continue
                    end_cpu = parent.cpu_times()
                    row["parent_cpu"] = (end_cpu.user + end_cpu.system - cpu.user - cpu.system)*1000
                    if i == 2:
                        row["rss_mib"] = sum(p.memory_info().rss for p in
                                             [parent, *parent.children(recursive=True)]) / 2**20
                        try:
                            row["gpu_mib"] = subprocess.check_output(
                                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                text=True, timeout=5).strip()
                        except (OSError, subprocess.SubprocessError):
                            pass
                    row.update(total=now, output=[(l.source, l.translation) for l in u.lines],
                               engine=client.last_qwen_engine, elapsed=(clock()-before)*1000)
                    print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
                    break
                else:
                    raise TimeoutError(i)
    finally:
        session.close()
        client.close()
        game._INDEX_MIN_TERMS = threshold


if __name__ == "__main__":
    if "PHASE1_THREADS" in os.environ:
        candidates.cv2.setNumThreads(int(os.environ["PHASE1_THREADS"]))
    print("Parent OpenCV", candidates.cv2.__version__, "threads", candidates.cv2.getNumThreads())
    cpu_only = os.environ.get("PHASE1_CPU_ONLY") == "1"
    if cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        allowed = psutil.Process().cpu_affinity()
        psutil.Process().cpu_affinity(allowed[:2])
        print("CPU affinity", psutil.Process().cpu_affinity(), flush=True)
    for label in sys.argv[1:] or ["base1", "trial1", "trial2", "base2"]:
        for flow in (("pivot",) if cpu_only else ("pivot", "direct")):
            sizes = ((1280, 240),) if os.environ.get("PHASE1_SMALL") == "1" else ((1280, 240), (1920, 1080))
            for size in sizes:
                run(label, flow, size)
