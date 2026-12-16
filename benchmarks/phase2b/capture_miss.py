"""Alternate old and new capture + detector methods on a single warmed OCR worker."""
import importlib.util
import sys
from types import MethodType, SimpleNamespace
from support import COLUMNS, LiveModelClient, OCRSettings, ms, session, shots, stats, table


def use_baseline(obj, module_path):
    spec = importlib.util.spec_from_file_location("before_capture", module_path)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    for name in ("_grab_dialogue_frame", "_run_detector"):
        setattr(obj, name, MethodType(getattr(old.LiveTextHookSession, name), obj))


def main(module_path, profile):
    client = LiveModelClient(ocr_settings=OCRSettings(det="tiny", rec="small"))
    sessions = [session(), session()]
    use_baseline(sessions[0], module_path)
    pair = [[], []]
    samples = shots()[:10]
    try:
        for obj in sessions:
            obj._should_locate = lambda: True
            obj._detector_factory = obj._ocr_probe_factory = lambda: client
            obj._detector_size = "tiny"
            obj._target = SimpleNamespace(pid=7, bounds=lambda: (0, 0, image.shape[1], image.shape[0]))
            obj._capture = SimpleNamespace(grab=lambda _: image)
        targets = []
        for image in samples:
            sessions[1]._locate_subtitles(("Go", "選択"))
            lines = sessions[1]._anchor_batch.lines
            targets.append(tuple([s for s in lines if s][:6] + ["Go", "選択"]))
        for i in range(-3, 60):
            image = samples[(i % 30) // 3].copy()
            image[-1, -1, -1] ^= i % 3
            first = (i + i // 30) % 2
            outcomes = []
            for j in (first, 1 - first):
                obj = sessions[j]
                start = ms()
                result = obj._locate_subtitles(targets[(i % 30) // 3])
                elapsed = ms() - start
                if i >= 0:
                    pair[j].append(elapsed)
                outcomes.append((result, obj._anchor_batch.lines))
            assert outcomes[0] == outcomes[1]
        row = [profile, len(pair[0]), *stats(pair)]
        print(row)
        table(f"capture-miss-{profile}.csv", "profile n " + COLUMNS, [row])
    finally:
        for obj in sessions:
            obj._detector = obj._anchor_rec = None
            obj.close()
        client.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
