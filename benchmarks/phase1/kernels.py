"""Paired microbenchmarks and exact parity checks, no app configuration writes."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase1"
sys.path[:0] = [str(ROOT / "models/live-runtime"), str(ROOT)]
if "--installed" not in sys.argv:
    sys.path.insert(1, str(OUT / "cv410"))

import cv2
import numpy as np
from core.game import live_game_dictionary as game
from core.game.live_game_dictionary import GameDictionary, GameTerm
from core.ocr import live_ocr_onnx as ocr
import candidates as c


def ms(fn):
    start = perf_counter_ns()
    result = fn()
    return (perf_counter_ns()-start)/1e6, result


def paired(base, trial, n=30):
    for _ in range(3):
        base()
        trial()
    rows = []
    for i in range(n):
        pair = (trial, base) if i % 2 else (base, trial)
        values = [ms(fn)[0] for fn in pair]
        rows.append(values[::-1] if i % 2 else values)
    return rows


def capture(results, threads, convert=c.convert):
    rng = np.random.default_rng(42)
    for h, w in [(240, 1280), (720, 1280), (1080, 1920), (1440, 2560), (2160, 3840)]:
        image = rng.integers(0, 256, (h+2, w+4, 4), dtype=np.uint8)[1:-1, 2:-2]
        for frame in [image, image[::-1, ::2], image[:, :, :3], image[:0]]:
            np.testing.assert_array_equal(c.baseline(frame), convert(frame), strict=True)
            for backend in [None, cv2]:
                answer = c.convert(frame, backend)
                np.testing.assert_array_equal(c.baseline(frame), answer, strict=True)
                assert answer.flags.c_contiguous
                if frame.shape[2] == 4:
                    assert not np.shares_memory(answer, frame)
        for t in threads:
            cv2.setNumThreads(t)
            results[f"capture/{w}x{h}/t{t}"] = paired(lambda: c.baseline(image), lambda: convert(image))
        if h == 1080:
            boxes = [image[y:y+180, 35:1315] for y in (60, 400, 830)]
            results["capture/3crops"] = paired(lambda: list(map(c.baseline, boxes)),
                                               lambda: list(map(convert, boxes)))


def terms(n, shared):
    rng = random.Random(8)
    for i in range(n):
        prefix = "東京都" if shared else "".join(chr(rng.randrange(0x5000, 0x8000)) for _ in range(3))
        yield GameTerm(prefix + chr(0x5000+i) + "大学", str(i), "both")


def scan(d, query, names):
    threshold = game._INDEX_MIN_TERMS
    try:
        game._INDEX_MIN_TERMS = sys.maxsize
        return d.dialogue(query, include_speaker_names=names)
    finally:
        game._INDEX_MIN_TERMS = threshold


def dictionary(results, costs):
    for n in (0, 50, 500, 2000, 10000):
        for shared in (False, True):
            d = GameDictionary()
            d.replace(terms(n, shared))
            query = "明日は東京都内の学校へ電車で行きます"
            key = f"dict/{n}/{'shared' if shared else 'mixed'}"
            def base():
                return scan(d, query, True)
            def trial():
                return d.dialogue(query, include_speaker_names=True)
            costs[key] = ms(trial)[0]
            assert base() == trial()
            results[key] = paired(base, trial)
            if n == 2000:
                for label, query in [("english", "Is this your university?"),
                                     ("both_ends", "明日は東京都内の大学へ行きます"),
                                     ("exact", d.entries[-1].source+"です"),
                                     ("typo", d.entries[-1].source[:-1]+"字です")]:
                    assert base() == trial()
                    results[key+"/"+label] = paired(base, trial)
                d.replace([*d.entries, GameTerm("ブエナビスタ", "Buena Vista", "both")])
                query = "ブエナビス夕さんが来た"
                assert base() == trial() == (("ブエナビス夕", "Buena Vista"),)
                results[key+"/accepted_typo"] = paired(base, trial)


def check_index():
    rng = random.Random(19)
    d = GameDictionary()
    count = hits = 0
    for version in range(2):
        items = list(terms(50, True)) + [
            GameTerm("デアリングタクト", str(version), "speaker"),
            GameTerm("カレンブーケドール", "C", "dialogue"),
            GameTerm("ブエナビスタ", "B", "both", ("ブエナビスダ",)),
            GameTerm("メロディーレーン", "M", "both"),
            GameTerm("スーパークリーク", "S", "both"),
            GameTerm("Annabelle", "A", "dialogue"),
        ]
        d.replace(items)
        samples = ["デアリノングタクト様とカレンブ一ケドール", "ブエナビス夕さんが来た",
                   "デアリングタク様", "デアリングタクト", "Annabelle, Annabe1le", "行かない？", "100", ""]
        for item in items[:-1]:
            key = item.source
            for i in range(len(key)):
                ch = rng.choice("一ーッ夕ノ田")
                for end, mid in ((i, ch), (i+1, ch), (i+1, "")):
                    samples.append("今日は" + key[:i] + mid + key[end:] + "さん")
        for query in samples:
            for names in (False, True):
                expected = scan(d, query, names)
                assert expected == d.dialogue(query, include_speaker_names=names), query
                count += 1
                hits += bool(expected)
    return [count, hits]


@contextmanager
def legacy_ocr():
    old = ocr._quad, ocr._confidence
    try:
        ocr._quad, ocr._confidence = c._quad, c._confidence
        yield
    finally:
        ocr._quad, ocr._confidence = old


def check_polygons(scores, width, height, options, results=None, key=None):
    def trial():
        return ocr._text_polygons(scores, width, height, **options)
    def base():
        with legacy_ocr():
            return trial()
    a, b = base(), trial()
    assert len(a) == len(b)
    for (x, conf), (y, other) in zip(a, b):
        np.testing.assert_array_equal(x, y, strict=True)
        assert conf == other
    if results is not None:
        results[key] = paired(base, trial)
    return len(a)


def polygons(results):
    options = dict(threshold=.3, box_threshold=.6, expansion=1.5, max_candidates=1000)
    checked = 0
    for count in (5, 50, 300):
        scores = np.zeros((544, 960), np.float32)
        for i in range(count):
            x, y = i % 20 * 47 + 4, i // 20 * 34 + 6
            scores[y:y+13, x:x+36] = .95
        checked += check_polygons(scores, 1920, 1080, options, results, f"post/{count}")
    rng = random.Random(4)
    for _ in range(60):
        scores = np.zeros((197, 363), np.float32)
        for _ in range(24):
            rect = ((rng.randrange(363), rng.randrange(197)),
                    (rng.randrange(2, 60), rng.randrange(2, 24)), rng.randrange(180))
            cv2.fillConvexPoly(scores, cv2.boxPoints(rect).astype(np.int32), rng.uniform(.31, 1))
        checked += check_polygons(scores, 731, 395, options)
    return checked


def gameplay(results):
    # Local images only. Never export pixels or recognized text.
    detector = ocr.OnnxTextDetector(ROOT/"models/live-ocr/PP-OCRv6_small_det_onnx")
    original = ocr._text_polygons
    inputs = []
    def collect(scores, width, height, **options):
        inputs.append((scores.copy(), width, height, options))
        return original(scores, width, height, **options)
    ocr._text_polygons = collect
    try:
        for path in sorted((ROOT/"outputs").glob("stella_*.png")):
            image = cv2.imread(str(path))
            if image is not None:
                next(detector.predict(image))
    finally:
        ocr._text_polygons = original
    counts = [check_polygons(*args) for args in inputs]
    if counts:
        def batch():
            return [original(s, w, h, **opts) for s, w, h, opts in inputs]
        def old_batch():
            with legacy_ocr():
                return batch()
        results["post/game_batch"] = paired(old_batch, batch)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--installed", action="store_true")
    parser.add_argument("--gameplay", action="store_true")
    parser.add_argument("--stage", choices=["p0", "p2", "p4"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    results, costs = {}, {}
    info = dict(opencv=cv2.__version__, numpy=np.__version__, ort=ocr.ort.__version__)
    if args.stage == "p0":
        from core.capture_pixels import capture_bgr
        capture(results, [1, cv2.getNumThreads()], capture_bgr)
    elif args.stage == "p4":
        info["polygons"] = polygons(results)
    elif args.stage == "p2":
        info["dictionary_checks_hits"] = check_index()
        dictionary(results, costs)
    else:
        capture(results, [1, ocr._cpu_threads()])
        info["polygons"] = polygons(results)
        info["dictionary_checks_hits"] = check_index()
        dictionary(results, costs)
    if args.gameplay:
        info["game_boxes"] = gameplay(results)
    print(info)
    payload = dict(info=info, first_lookup=costs, pairs=results)
    prefix = args.stage or "kernels"
    (OUT/f"{prefix}-{cv2.__version__}.json").write_text(json.dumps(payload), encoding="utf8")
