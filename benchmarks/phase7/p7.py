"""Standalone P7 runner. Start a fresh Python process per revision."""
import os, sys, json, hashlib, time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase7"
rev, suite, profile = sys.argv[1:4]
stage = OUT / ("native-"+rev if profile == "native" else rev)
paths = [str(ROOT/"models/live-runtime"), str(ROOT/"outputs/phase1/cv410")]
sys.path[:0] = [*paths, str(stage), str(ROOT/"benchmarks/phase2a"), str(ROOT/"benchmarks/phase1")]
import psutil
if profile.startswith("cpu"):
    psutil.Process().cpu_affinity(list(range(int(profile.split("_")[0][3:]))))
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.update(LIVE_PYTHONPATH=os.pathsep.join(paths), LIVE_TIMING_LOG="0", LIVE_TIMING_LOG_PATH="",
                  MANGALENS_OCR_EP="cpu")
import cv2
import numpy as np
from core.live import live_translation as lt
from core.translation import live_models
from core.settings.ocr_settings import OCRSettings
assert stage in Path(lt.__file__).parents and stage in live_models._WORKER.parents
Client = live_models.LiveModelClient
shots = sorted((ROOT/"outputs").glob("stella_*.png"))
assert len(shots) == 32
def ms():
    return time.perf_counter()*1000

def digest(obj):
    return hashlib.sha256(repr(obj).encode()).hexdigest()

def save(name, rows):
    (OUT/rev/f"{profile}-{name}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    print(rev, profile, name, len(rows), round(sum(r["total"] for r in rows)/len(rows),2), flush=True)

def convert(frame):
    return lt._MssCapture(SimpleNamespace(grab=lambda _: frame)).grab((0,0,frame.shape[1],frame.shape[0]))

def components():
    from core.game.live_game_dictionary import GameDictionary, GameTerm
    import random
    base = cv2.imread(str(shots[0]), cv2.IMREAD_COLOR)
    for height in (720,1080,1440,2160):
        img = cv2.cvtColor(cv2.resize(base, (height*16//9+8, height)), cv2.COLOR_BGR2BGRA)[:,4:-4]
        rows = []
        for i in range(-3,30):
            t = ms()
            result = convert(img)
            elapsed = ms()-t
            assert np.array_equal(result, img[:,:,:3]) and not np.shares_memory(result,img)
            if i>=0:
                rows.append(dict(total=elapsed,output=height))
        save(f"capture{height}",rows)
    for n in (50,500,2000):
        d = GameDictionary()
        rng = random.Random(8)
        d.replace([GameTerm("".join(chr(rng.randrange(0x5000,0x8000)) for _ in range(3))+chr(0x5000+i)+"大学",str(i),"both") for i in range(n)] + [GameTerm("学校","trường học","dialogue")])
        rows = []
        for i in range(-3,30):
            t = ms()
            value = d.dialogue("明日は東京都内の学校へ電車で行きます",include_speaker_names=True)
            elapsed = ms()-t
            if i>=0:
                rows.append(dict(total=elapsed,output=digest(value)))
        save(f"dict{n}",rows)

def models():
    from core.ocr.live_ocr_onnx import OnnxOCR
    assets = ROOT/"models/live-ocr"
    for size in ("tiny","small","medium"):
        ocr = OnnxOCR(assets/f"PP-OCRv6_{size}_det_onnx", assets/f"PP-OCRv6_{size}_rec_onnx")
        rows = []
        for path in shots[:2]+shots:
            img = cv2.imread(str(path))
            t = ms()
            r = next(ocr.predict(img))
            elapsed = ms()-t
            output = digest((r["rec_texts"],[(a.shape,a.dtype.str,hashlib.sha256(a.tobytes()).hexdigest())
                             for a in map(np.asarray,(r["det_scores"],r["rec_scores"],r["rec_polys"]))]))
            rows.append(dict(total=elapsed,output=output,count=len(r["rec_texts"]),provider=ocr.detector.session.get_providers()[0]))
        save("onnx-"+size, rows[2:])
        del ocr

if __name__ == "__main__":
    globals()[suite]()
