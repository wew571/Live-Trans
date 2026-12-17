"""Session lifecycle and memory smoke test, synthetic evidence, no model timing."""
from p7 import *
from hook_trial import session, h
import gc

def main():
    from core.ocr import live_ocr_gate
    from unittest.mock import patch
    # Simulate the optional OpenCV import failing, including a strided one-pixel slice.
    if rev != "b7a7342":
        from core import capture_pixels
        with patch.object(capture_pixels, "_opencv", return_value=None):
            src = np.arange(256,dtype=np.uint8).reshape(8,8,4)
            for view in (src[:1,:1],src[:,1::2]):
                out = convert(view)
                assert np.array_equal(out,view[:,:,:3]) and not np.shares_memory(out,src)
    proc = psutil.Process()
    image = np.zeros((180,320,3), np.uint8)
    boxes = [(10,20,210,45),(10,100,210,125)]
    worker = object()
    obj = session()
    obj._should_locate = lambda: True
    obj._target = SimpleNamespace(pid=7, bounds=lambda: (0,0,320,180))
    obj._capture = SimpleNamespace(grab=lambda _:image)
    obj._detector_factory = lambda: SimpleNamespace(close=lambda:None,ocr_worker_scope=lambda:worker,
        detect_text=lambda *args,**kw:[(box,.98) for box in boxes])
    obj._ocr_probe_factory = lambda: SimpleNamespace(close=lambda:None,recognition_cache_scope=lambda:worker,
        recognize_boxes=lambda *args: list(lines))
    samples = []
    try:
        with patch.object(h, "_CAPTURE_POLL_TIMEOUT_SECONDS", 0):
            for i in range(10000):
                if i%1000 == 0:
                    obj.clear_context()
                image[30,20,0] = (i//2)%256
                lines = (f"I cannot go {i//2}",f"Train {i//2}")
                outcome = obj._locate_subtitles(lines[::-1] if i%2 else lines)
                if i%2:
                    assert outcome.boxes == prior[::-1] and all(prior) and prior[0]!=prior[1]
                prior = outcome.boxes
                if (i+1)%1000 == 0:
                    gc.collect()
                    matcher = getattr(obj,"_anchor_matcher",None)
                    samples.append([i+1,round(proc.memory_info().rss/2**20,2),
                                    matcher._score.cache_info().currsize if matcher else 0])
    finally:
        obj.close()
    print(rev,samples,flush=True)
    (OUT/f"stress-{rev}.json").write_text(json.dumps(samples))

if __name__ == "__main__":
    main()
