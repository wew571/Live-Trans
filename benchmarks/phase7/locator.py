"""Live capture polling, real OCR worker, synthetic arrival schedule."""
from p7 import *
from hook_trial import session


def main():
    client = Client(ocr_settings=OCRSettings(det="tiny",rec="small"))
    obj = session()
    obj._should_locate = lambda: True
    obj._detector_factory = obj._ocr_probe_factory = lambda: client
    obj._detector_size = "tiny"
    obj._target = SimpleNamespace(pid=7,bounds=lambda:(0,0,frame.shape[1],frame.shape[0]))
    def detect(*args, **kwargs):
        row["det"] += 1
        return orig_det(*args, **kwargs)
    def recognize(*args, **kwargs):
        row["rec"] += 1
        texts = orig_rec(*args, **kwargs)
        row["texts"] = texts
        return texts
    orig_det, orig_rec = client.detect_text, client.recognize_boxes
    client.detect_text,client.recognize_boxes = detect,recognize
    try:
        samples = []
        for path in shots[:12]:
            frame = cv2.imread(str(path))
            row = dict(det=0,rec=0)
            obj.clear_context()
            obj._reset_capture()
            obj._capture = SimpleNamespace(grab=lambda _:frame)
            obj._locate_subtitles(("Go","選択"))
            samples.append((frame,tuple([t for t in row["texts"] if t][:6]+["Go","選択"])))
        for case in ("static","moving"):
            obj.clear_context()
            obj._reset_capture()
            obj._capture = SimpleNamespace(grab=lambda _:next(polls,None))
            rows = []
            for img,targets in samples:
                for k in range(3):
                    frame = img.copy()
                    if case == "moving":
                        frame[-1,-1,2] ^= k
                    polls = iter([frame])
                    row = dict(det=0,rec=0)
                    start = ms()
                    result = obj._locate_subtitles(targets)
                    row["total"] = ms()-start
                    row.pop("texts",None)
                    row.update(output=digest(result),count=sum(bool(b) for b in result.boxes))
                    rows.append(row)
            save("locator-"+case,rows)
    finally:
        obj._detector = obj._anchor_rec = None
        obj.close()
        client.close()


if __name__ == "__main__":
    main()
