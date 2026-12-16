"""Measure the same ordered rec batch with a one-entry, exact-pixel memo per replay."""
from common import ROOT, ms, summary, table
from hook_trial import session
from core.translation.live_models import LiveModelClient, _validate_recognition_boxes
from core.settings.ocr_settings import OCRSettings
import cv2
import numpy as np


class LastBatch:
    """Private to one ordered replay, worker and rec configuration."""
    def __init__(self, client):
        self.client = client
        self.previous = None
        self.hits = 0

    def recognize(self, frame, boxes):
        coords = _validate_recognition_boxes(boxes, frame.shape[1], frame.shape[0])
        images = [frame[y:b,x:r] for x,y,r,b in coords]
        if self.previous is not None:
            old, tiles, texts = self.previous
            if coords == old and all(np.array_equal(a,b) for a,b in zip(images,tiles,strict=True)):
                self.hits += 1
                return list(texts)
        self.previous = None
        result = self.client.recognize_boxes(frame, boxes)
        if (result and len(result) == len(boxes) and all(isinstance(t,str) for t in result)
                and sum(im.nbytes for im in images) <= 8*1024*1024):
            self.previous = coords, [im.copy() for im in images], tuple(result)
        return result


def main():
    client = LiveModelClient(ocr_settings=OCRSettings(det="tiny",rec="small"))
    obj = session()
    obj._should_locate = lambda: True
    shots = sorted((ROOT/"outputs").glob("stella_*.png"))
    assert shots
    samples = []
    try:
        for path in shots:
            frame = cv2.imread(str(path))
            region = (0,0,frame.shape[1],frame.shape[0])
            det = client.detect_text(frame,size="tiny")
            obj._grab_dialogue_frame = lambda: (frame,region)
            obj._run_detector = lambda _: det
            obj._run_anchor_recognizer = lambda _,boxes,revision: samples.append((frame,list(boxes)))
            obj._locate_subtitles(("Go","選択"))
        assert samples
        for _ in range(2):
            client.recognize_boxes(*samples[0])
        rows = []
        for name, data in (("original",samples),("repeat", [item for item in samples for _ in range(2)])):
            memo = LastBatch(client)
            times = [[],[]]
            for i,(frame,boxes) in enumerate(data):
                results = []
                for j in (i%2,1-i%2):
                    fn = memo.recognize if j else client.recognize_boxes
                    start = ms()
                    results.append(fn(frame,boxes))
                    times[j].append(ms()-start)
                assert results[0] == results[1] and results[0] is not None
            row = [name,len(data),memo.hits,*summary(times[0]),*summary(times[1]),
                   round(sum(times[0])),round(sum(times[1]))]
            print(row,flush=True)
            rows.append(row)
        table("anchor_rec.csv","input frames hits base50 base95 trial50 trial95 base_sum trial_sum",rows)
        frame,boxes = samples[0]
        memo = LastBatch(client)
        memo.recognize(frame,boxes)
        changed = frame.copy()
        x,y,_,_ = boxes[0]
        changed[y,x,0] ^= 1
        assert memo.recognize(changed,boxes) == client.recognize_boxes(changed,boxes)
        assert memo.hits == 0
        if len(boxes)>1:
            memo.recognize(changed,boxes[::-1])
            assert memo.hits == 0
    finally:
        obj.close()
        client.close()


if __name__ == "__main__":
    main()
