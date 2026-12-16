"""P6.6. The capture replay supplies the independent snapshot already made by grab."""
import sys
from support import (COLUMNS, LiveModelClient, OCRSettings, cv2, ms, np, session,
                     shots, stats, table)


class LastDetection:
    def __init__(self):
        self.previous = None
        self.hits = 0

    def run(self, image, snapshot, scope, detect, proof=None):
        old, self.previous = self.previous, None
        # Only the full BGR capture is eligible, never the legacy cropped pass.
        eligible = (scope is not None and image.dtype == np.uint8
                    and image.shape == snapshot.shape and image.nbytes <= 24 * 1024**2)
        if eligible and old is not None and old[0] == scope:
            try:
                # A capture comparison can prove equality only to the exact
                # snapshot backing the last successful detection.
                same = (np.array_equal(old[1], image) if proof is None
                        else proof[0] is old[1] and proof[1])
            except MemoryError:
                same = False
            if same:
                self.hits += 1
                self.previous = scope, snapshot, old[2]
                return list(old[2])
        boxes = detect(image)
        if eligible and boxes is not None:
            self.previous = scope, snapshot, tuple(boxes)
        return boxes


def checks():
    memo = LastDetection()
    a = np.zeros((24, 24, 3), np.uint8)
    def call(key=1, value=()):
        return memo.run(a, a.copy(), key, lambda _: value)
    call()
    assert call() == [] and memo.hits == 1
    a[-1, -1, -1] ^= 1
    assert call(value=None) is None
    call()
    call(2)
    call(None)
    call(2)
    assert memo.hits == 1
    memo.run(a, a.copy(), 2, lambda _: [], (a.copy(), True))
    assert memo.hits == 1


def main(profile):
    checks()
    frames = shots()
    client = LiveModelClient(ocr_settings=OCRSettings(det="tiny", rec="small"))
    sessions = [session(), session()]
    rows = []
    try:
        for obj in sessions:
            obj._should_locate = lambda: True
            obj._detector_factory = obj._ocr_probe_factory = lambda: client
            obj._detector_size = "tiny"
        detectors = [s._run_detector for s in sessions]
        samples = []
        for frame in frames:
            obj._grab_dialogue_frame = lambda: (frame, (0, 0, frame.shape[1], frame.shape[0]))
            obj._locate_subtitles(("Go", "選択"))
            targets = tuple([t for t in obj._anchor_batch.lines if t][:6] + ["Go", "選択"])
            samples.append((frame, targets))

        def moving():
            for frame, targets in samples[:10]:
                for k in range(3):
                    changed = frame.copy()
                    changed[-1, -1, 2] ^= k
                    yield changed, targets

        for case, seq in (("original", samples), ("static", [s for s in samples for _ in range(2)]),
                          ("pixel", list(moving()))):
            if profile in ("recheck", "capture"):
                if case != "original":
                    continue
                seq = seq * 2
            for obj in sessions:
                obj.clear()
            memo = LastDetection()
            last = None
            total, det = [[], []], [[], []]
            positions = 0
            for i, (frame, targets) in enumerate(seq):
                if i and profile == "recheck" and i % len(samples) == 0:
                    for obj in sessions:
                        obj.clear()
                    memo.previous = None
                    last = None
                # Model the final full-frame comparison already made in grab.
                # Both branches share the capture stage outside locator timing.
                proof = None
                if profile == "capture":
                    proof = (last, last is not None and np.array_equal(last, frame))
                snapshot = frame.copy()
                last = snapshot
                outputs = []
                first = (i + (i // len(samples) if profile != "default" else 0)) % 2
                for j in (first, 1 - first):
                    obj = sessions[j]
                    obj._grab_dialogue_frame = lambda: (frame, (0, 0, frame.shape[1], frame.shape[0]))
                    detected = []
                    def timed(image):
                        start = ms()
                        if j:
                            scope = (client.recognition_cache_scope(), obj._detector_size, obj._capture_generation)
                            boxes = memo.run(image, snapshot, scope if scope[0] else None, detectors[j], proof)
                        else:
                            boxes = detectors[j](image)
                        det[j].append(ms() - start)
                        assert boxes is not None
                        detected.append(boxes)
                        return boxes
                    obj._run_detector = timed
                    start = ms()
                    outcome = obj._locate_subtitles(targets)
                    total[j].append(ms() - start)
                    outputs.append((detected, obj._anchor_batch.lines, outcome))
                assert outputs[0] == outputs[1], (case, i)
                positions += sum(bool(b) for b in outcome.boxes)
            if case == "pixel":
                assert memo.hits == 0
            for metric, pair in (("det", det), ("locator", total)):
                row = [case, metric, len(seq), memo.hits, positions, *stats(pair)]
                rows.append(row)
                print(row, flush=True)
            table("detect-" + profile + ".csv", "case metric n hits positions " + COLUMNS, rows)
    finally:
        for obj in sessions:
            obj._detector = obj._anchor_rec = None
            obj.close()
        client.close()


if __name__ == "__main__":
    main(sys.argv[1])
