"""Benchmark cleaning, widget queues, anchor matching and timing boundaries."""
from unittest.mock import patch
from types import SimpleNamespace
from common import ROOT, ms, summary, table
from hook_trial import trial, h, cleaner, event, session, submit
from core.translation.live_models import LiveModelClient
from core.settings.ocr_settings import OCRSettings
import cv2


def paired(label, fn, n, size):
    samples = [[], []]
    for i in range(-3, n):
        results = []
        for j in (i%2, 1-i%2):
            with trial(j):
                start = ms()
                results.append(fn())
                elapsed = ms()-start
            if i >= 0:
                samples[j].append(elapsed)
        assert results[0] == results[1], label
    a, b = map(summary, samples)
    return [label, n, size, *a, *b, round(size*1000/a[0]), round(size*1000/b[0])]


def process(events):
    obj = session(dual=True)
    try:
        submit(obj, events)
        return ([slot.pending_items for slot in obj._slots], obj.hook_diagnostics()["counts"])
    finally:
        obj.close()


def micro():
    rows = []
    for label, mod in (("redraw",8), ("unique",512)):
        payloads = [dict(stream="story", speaker="Alice",
                         text=f"<b>We cannot take train {i%mod}.</b>" if i%2 else f"今日は第{i%mod}回です。")
                    for i in range(512)]
        def clean():
            return [cleaner.clean_hook_event(p, engine_id="unity") for p in payloads]
        rows.append(paired("clean_"+label,clean,30,len(payloads)))
    anchors = [f"Chapter {i}: We have {i*2} tickets." for i in range(12)]
    for name, blocks in (("exact",anchors),("typo",[t.replace("have","havo") for t in anchors])):
        def match():
            return [h._anchor_text_similarity(s,b) for s in anchors for b in blocks]
        rows.append(paired("score_"+name,match,30,144))
    for label, seq in [
        ("duplicates",[event("a", i, "I cannot go.") for i in range(1,513)]),
        ("replace",[event("a",i,f"Chapter {i} begins.") for i in range(1,129)]),
        ("dual",[event(f"w{i%8}",i,f"Choice {i}?", "menu" if i%2 else "story") for i in range(1,129)]),
    ]:
        rows.append(paired("queue_"+label,lambda: process(seq),30,len(seq)))
    table("hook_micro.csv","case n units base50 base95 trial50 trial95 base_units_s trial_units_s", rows)
    for row in rows:
        print(row,flush=True)


def queue_boundary():
    # A redraw at 35 ms arrives inside today's window, outside a 30 ms trial.
    rows = []
    for delay in (10, 29, 35, 44, 46, 60):
        for gather in (45, 30):
            obj = session()
            try:
                with patch.object(h, "_BURST_GATHER_SECONDS", gather/1000), patch.object(h,"perf_counter",return_value=10):
                    submit(obj,[event("w1",1,"We should go home.")])
                with patch.object(h,"perf_counter",return_value=10+delay/1000):
                    ready = obj._next_gather_wait_locked() <= 0
                    if ready:
                        obj._slots[0].gathering = False
                        obj._inflight_tasks = (SimpleNamespace(slot_index=0, turn=obj._slots[0].pending_items[0]),)
                    submit(obj,[event("w2",1,"We should\ngo home.")])
                    rows.append([delay,gather,int(ready),len(obj._slots[0].pending_items)])
            finally:
                obj.close()
    table("queue_boundary.csv","arrival_ms window_ms ready_before_redraw pending",rows)
    assert [35,45,0,1] in rows and [35,30,1,2] in rows


def locations():
    files = sorted((ROOT/"outputs").glob("stella_*.png"))
    if not files:
        raise SystemExit("No local screenshots for anchor replay")
    client = LiveModelClient(ocr_settings=OCRSettings(det="tiny", rec="small"))
    obj = session()
    obj._should_locate = lambda: True
    times = []
    corpus = []
    try:
        for path in files:
            img = cv2.imread(str(path))
            height,width = img.shape[:2]
            region = (0,0,width,height)
            t = ms()
            detections = client.detect_text(img,size="tiny")
            det = ms()-t
            records = []
            def recognize(frame,boxes,revision):
                start = ms()
                lines = client.recognize_boxes(frame,boxes)
                assert lines is not None
                records.append((tuple(boxes),lines,ms()-start))
                return lines
            obj._grab_dialogue_frame = lambda: (img,region)
            obj._run_detector = lambda frame: detections
            obj._run_anchor_recognizer = recognize
            obj._locate_subtitles(("Go", "選択"))
            if not records:
                continue
            boxes, lines, rec = records[0]
            targets = tuple([s for s in lines if s][:6] + ["Go","選択"])
            times.append([det,rec,len(boxes)])
            corpus.append((img,region,detections,boxes,lines,targets))
        assert corpus
        def replay():
            outcomes = []
            for img,region,detections,boxes,lines,targets in corpus:
                obj._grab_dialogue_frame = lambda: (img,region)
                obj._run_detector = lambda frame: detections
                def recorded(frame, requested, revision):
                    assert tuple(requested) == boxes
                    return lines
                obj._run_anchor_recognizer = recorded
                outcomes.append(obj._locate_subtitles(targets))
            return outcomes
        outcomes = replay()
        assert any(any(o.boxes) for o in outcomes)
        print("anchor outcomes",len(outcomes),sum(sum(bool(b) for b in o.boxes) for o in outcomes))
        rows = [paired("recorded_anchors",replay,30,len(corpus))]
        table("anchor.csv","case n frames base50 base95 trial50 trial95 base_frames_s trial_frames_s",rows)
        table("anchor_models.csv","det_ms rec_ms boxes",times)
        print(rows, flush=True)
    finally:
        obj.close()
        client.close()


if __name__ == "__main__":
    micro()
    queue_boundary()
    locations()
