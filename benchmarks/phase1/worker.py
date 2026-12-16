"""Private entry point, selected only by replay.py's child process."""
import json
from inspect import getclosurevars
import os
from pathlib import Path
import sys
from time import perf_counter

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [*os.environ["LIVE_PYTHONPATH"].split(os.pathsep), str(root)]
from core.translation import live_inference_worker as worker
from core.ocr import live_ocr_onnx as ocr
from core.translation import live_translator
import candidates

stage = os.environ.get("PHASE1_STAGE")
if stage in ("p0", "p2") or os.environ["PHASE1_VARIANT"] == "base":
    ocr._quad, ocr._confidence = candidates._quad, candidates._confidence

stats = {}
if os.environ.get("PHASE1_CPU_ONLY") == "1":
    import psutil
    stats["affinity"] = psutil.Process().cpu_affinity()
    if len(stats["affinity"]) > 2:
        psutil.Process().cpu_affinity(stats["affinity"][:2])
        stats["affinity"] = psutil.Process().cpu_affinity()
load = live_translator._load_portable_ct2


def track_ct2(key, *args, **kwargs):
    translate = load(key, *args, **kwargs)

    def call(texts):
        result = translate(texts)
        model = getclosurevars(translate).nonlocals["model"]
        stats[key] = [model.device, model.compute_type]
        return result
    return call


live_translator._load_portable_ct2 = track_ct2
polygons = ocr._text_polygons
detect = ocr.OnnxTextDetector.predict
predict = ocr.OnnxOCR.predict


def timed_polygons(*args, **kwargs):
    t = perf_counter()
    result = polygons(*args, **kwargs)
    stats["post"] = (perf_counter() - t) * 1000
    return result


def timed_detect(self, *args, **kwargs):
    t = perf_counter()
    result = next(detect(self, *args, **kwargs))
    stats["det"] = (perf_counter() - t) * 1000 - stats["post"]
    yield result


def timed_predict(self, *args, **kwargs):
    t = perf_counter()
    result = next(predict(self, *args, **kwargs))
    stats["rec_crop"] = (perf_counter() - t) * 1000 - stats["det"] - stats["post"]
    stats["provider"] = self.detector.session.get_providers()[0]
    stats["cv"] = ocr.cv2.__version__
    with open(os.environ["PHASE1_LOG"], "a", encoding="utf8") as log:
        print(json.dumps(stats), file=log)
    yield result


ocr._text_polygons = timed_polygons
ocr.OnnxTextDetector.predict = timed_detect
ocr.OnnxOCR.predict = timed_predict
if __name__ == "__main__":
    worker.main()
