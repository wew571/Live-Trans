"""Paired Text Hook locator replay. Only detection and capture are recorded."""
from common import ROOT, ms, summary, table
from hook_trial import session
from core.translation.live_models import LiveModelClient
from core.settings.ocr_settings import OCRSettings
import cv2
import sys


def main(rec, profile, rounds="1"):
    rounds = int(rounds)
    client = LiveModelClient(ocr_settings=OCRSettings(det="tiny", rec=rec))
    obj = session()
    obj._should_locate = lambda: True
    obj._ocr_probe_factory = lambda: client
    original = obj._run_anchor_recognizer
    records = []

    def measure(frame, boxes, revision):
        start = ms()
        lines = original(frame, boxes, revision)
        assert lines is not None
        records.append((ms()-start, lines))
        return lines

    def baseline(frame, boxes, revision):
        start = ms()
        lines = client.recognize_boxes(frame, boxes)
        records.append((ms()-start, lines))
        return lines

    obj._run_anchor_recognizer = measure
    rows = []
    try:
        samples = []
        for path in sorted((ROOT/"outputs").glob("stella_*.png")):
            frame = cv2.imread(str(path))
            region = (0, 0, frame.shape[1], frame.shape[0])
            det = client.detect_text(frame, size="tiny")
            obj._grab_dialogue_frame = lambda: (frame, region)
            obj._run_detector = lambda _: det
            records.clear()
            obj._locate_subtitles(("Go", "選択"))
            if records:
                targets = tuple([s for s in records[0][1] if s][:6] + ["Go", "選択"])
                samples.append((frame, region, det, targets))
        assert samples
        for case, data in (("original", samples), ("repeat", [s for s in samples for _ in range(2)])):
            obj.clear()
            hits = positions = 0
            times = [[], []]
            locate = [[], []]
            misses = [[], []]
            for i, (frame, region, det, targets) in enumerate(data * rounds):
                if i % len(data) == 0:
                    obj.clear()
                obj._grab_dialogue_frame = lambda: (frame, region)
                obj._run_detector = lambda _: det
                results = []
                first = (i + i // len(data)) % 2
                for j in (first, 1-first):
                    records.clear()
                    before = obj._anchor_batch
                    if not j:
                        obj._run_anchor_recognizer = baseline
                    else:
                        obj._run_anchor_recognizer = measure
                    start = ms()
                    outcome = obj._locate_subtitles(targets)
                    locate[j].append(ms()-start)
                    assert len(records) == 1
                    times[j].append(records[0][0])
                    results.append((records[0][1], outcome))
                    if j:
                        hit = before is not None and before is obj._anchor_batch
                assert results[0] == results[1]
                hits += hit
                positions += sum(bool(b) for b in outcome.boxes)
                if not hit:
                    for j in range(2):
                        misses[j].append(times[j][-1])
            for metric, pair in (("rec", times), ("locator", locate), ("miss", misses)):
                row = [rec, profile, case, metric, len(pair[0]), hits, positions,
                       *summary(pair[0]), *summary(pair[1]), *(round(sum(v)) for v in pair)]
                print(row, flush=True)
                rows.append(row)
            table(f"integrated-{rec}-{profile}.csv",
                  "model profile case metric n hits positions base50 base95 trial50 trial95 base_sum trial_sum", rows)
    finally:
        obj.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
