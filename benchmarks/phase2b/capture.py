"""P6.6B. Run before and after from the same 2B workspace, with identical fixtures."""
import hashlib
import json
import sys
from types import SimpleNamespace
from support import OUT, LiveModelClient, OCRSettings, ms, session, shots, summary, table
from capture_miss import use_baseline


def main(label, profile, baseline_path=None):
    if label not in ("base", "integrated") or (label == "base") != bool(baseline_path):
        raise ValueError("Supply the old live_text_hook.py path only for the base run")
    client = LiveModelClient(ocr_settings=OCRSettings(det="tiny", rec="small"))
    frames = shots()
    obj = session()
    if baseline_path:
        use_baseline(obj, baseline_path)
    obj._should_locate = lambda: True
    obj._detector_factory = obj._ocr_probe_factory = lambda: client
    obj._detector_size = "tiny"
    obj._target = SimpleNamespace(pid=7, hwnd=1, bounds=lambda: (0, 0, image.shape[1], image.shape[0]))
    # First poll delivers the given frame. No additional frame arrives during the wait.
    obj._capture = SimpleNamespace(grab=lambda _: next(polls, None))
    detect = client.detect_text
    calls = []
    def counted(frame, **options):
        calls.append(1)
        return detect(frame, **options)
    client.detect_text = counted
    rows = []
    try:
        samples = []
        for image in frames:
            polls = iter([image])
            obj._locate_subtitles(("Go", "選択"))
            samples.append((image, tuple([t for t in obj._anchor_batch.lines if t][:6] + ["Go", "選択"])))
        def changed():
            for image, targets in samples[:10]:
                for k in range(3):
                    other = image.copy()
                    other[-1, -1, -1] ^= k
                    yield other, targets
        for case, data in (("original", samples), ("repeat", [s for s in samples for _ in range(2)]),
                           ("pixel", list(changed()))):
            obj.clear_context()
            obj._reset_capture()
            obj._capture = SimpleNamespace(grab=lambda _: next(polls, None))
            calls.clear()
            durations = []
            digest = hashlib.sha256()
            positions = 0
            for image, targets in data:
                polls = iter([image])
                start = ms()
                result = obj._locate_subtitles(targets)
                durations.append(ms() - start)
                positions += sum(bool(b) for b in result.boxes)
                digest.update(repr((result, obj._anchor_batch.lines)).encode())
            row = [label, profile, case, len(data), len(calls), positions, *summary(durations),
                   round(sum(durations), 2), digest.hexdigest()]
            print(row, flush=True)
            rows.append(row)
        path = OUT / f"capture-{profile}-base.json"
        if label == "base":
            path.write_text(json.dumps(rows), encoding="utf8")
        else:
            base = json.loads(path.read_text("utf8"))
            for old, new in zip(base, rows, strict=True):
                assert old[-1] == new[-1] and old[2:4] == new[2:4]
                assert old[4] == old[3]
                assert new[4] == old[4] if new[2] == "pixel" else new[4] < old[4]
            table(f"capture-{profile}.csv", "variant profile case frames calls positions p50 p95 sum digest",
                  base + rows)
    finally:
        obj._detector = obj._anchor_rec = None
        obj.close()
        client.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
