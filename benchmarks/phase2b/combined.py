"""P6.2 paired replay on top of P6.4 and P6.6B. Use trusted baseline files only."""
import importlib.util
import sys

from types import SimpleNamespace
from unittest.mock import patch
from support import COLUMNS, OUT, LiveModelClient, OCRSettings, ms, session, shots, stats, table
import hook_trial



def load_old(name):
    spec = importlib.util.spec_from_file_location(name, OUT / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def baseline():
    old = load_old("before_matching")
    old.is_widget_redraw = load_old("before_turns").is_widget_redraw
    return old


def locate(profile):
    old = baseline()
    with patch.object(hook_trial, "h", old):
        sessions = [session()]
    sessions.append(session())
    client = LiveModelClient(ocr_settings=OCRSettings(det="tiny", rec="small"))
    calls = [0, 0]
    def count(fn, index):
        def run(*args, **kwargs):
            calls[index] += 1
            return fn(*args, **kwargs)
        return run
    client.detect_text = count(client.detect_text, 0)
    client.recognize_boxes = count(client.recognize_boxes, 1)
    rows = []
    try:
        for obj in sessions:
            obj._should_locate = lambda: True
            obj._detector_factory = obj._ocr_probe_factory = lambda: client
            obj._detector_size = "tiny"
            obj._target = SimpleNamespace(pid=7, bounds=lambda: (0, 0, image.shape[1], image.shape[0]))
        samples = []
        for image in shots():
            obj._capture = SimpleNamespace(grab=lambda _: image)
            obj._locate_subtitles(("Go", "選択"))
            targets = tuple([t for t in obj._anchor_batch.lines if t][:6] + ["Go", "選択"])
            samples.append((image, targets))
        for case, data in (("original", samples), ("repeat", [s for s in samples for _ in range(2)])):
            pair = [[], []]
            positions = det = rec = 0
            for obj in sessions:
                obj.clear_context()
                obj._reset_capture()
                obj._capture = SimpleNamespace(grab=lambda _: next(polls, None))
            for i, (image, targets) in enumerate(data):
                first = (i + i // 2) % 2
                results = []
                for j in (first, 1-first):
                    obj = sessions[j]
                    polls = iter([image])
                    calls[:] = [0, 0]
                    start = ms()
                    outcome = obj._locate_subtitles(targets)
                    pair[j].append(ms()-start)
                    results.append((vars(outcome), obj._anchor_batch.lines, tuple(calls)))
                assert results[0] == results[1], (case, i)
                positions += sum(bool(b) for b in outcome.boxes)
                det += calls[0]
                rec += calls[1]
            row = [profile, case, len(data), positions, det, rec, *stats(pair)]
            print(row, flush=True)
            rows.append(row)
            table(f"combined-{profile}.csv", "profile case frames positions det rec " + COLUMNS, rows)
    finally:
        for obj in sessions:
            obj._detector = obj._anchor_rec = None
            obj.close()
        client.close()


if __name__ == "__main__":
    locate(sys.argv[1])
