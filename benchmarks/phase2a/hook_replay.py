"""Replay validated synthetic events into the real translation loop, without attaching to a game."""
from common import OUT, ms, summary, table
from hook_trial import h, session, submit, trial, event
from core.settings.ocr_settings import OCRSettings
from core.translation.live_models import LiveModelClient
import json
import sys
import numpy as np
from contextlib import nullcontext
from types import SimpleNamespace

from threading import Thread
from time import sleep

PAIRS = [
    ("Ready to go?", "Wait here."), ("こんにちは。", "行こう！"),
    ("Do not go there.", "Stay here."), ("行きます。", "待ってください。"),
    ("There are 12 tickets.", "Buy now"), ("今日は行けません。", "また明日。"),
    ("There are 13 tickets.", "Go back"), ("行きません。", "帰りましょう。"),
    ("I will be there at seven.", "I agree."), ("駅で待っています。", "いいえ。"),
    ("We should go home.", "Yes, please."), ("電車はまだ来ません。", "もう一度。"),
]


class Borrowed:
    def __init__(self, client):
        self.client = client
        self.starts = []

    def __getattr__(self, name):
        return getattr(self.client, name)

    def translate_contextual(self, text, *, on_partial=None, **kwargs):
        self.starts.append(ms())
        return self.client.translate_contextual(text, on_partial=on_partial, **kwargs)

    def translate(self, texts):
        self.starts.append(ms())
        return self.client.translate(texts)

    def close(self):
        pass


def replay(client, direct, mode, lines, cache=None, *, detection=None):
    proxy = Borrowed(client)
    obj = session(proxy, dual=mode == "dual", contextual=direct)
    if mode == "single":
        lines = lines[:1]
    boxes = {line: (100, 100+200*i, 760, 180+200*i) for i,line in enumerate(lines)}
    obj._should_locate = lambda: True
    if cache is None:
        obj._locate_subtitles = lambda targets: h._LocateOutcome(
            (960, 540), tuple(boxes.get(text) for text in targets), tuple(targets), True, True)
    else:
        # Exercise the real locator with deterministic OCR evidence for each event.
        frame = np.zeros((540, 960, 3), np.uint8)
        by_box = {box: text for text, box in boxes.items()}
        reads = []
        def recognize(image, requested):
            reads.append(1)
            return [by_box[tuple(box)] for box in requested]
        probe = SimpleNamespace(recognize_boxes=recognize, close=lambda: None,
                                recognition_cache_scope=lambda: "fixed" if cache else None)
        obj._ocr_probe_factory = lambda: probe
        if detection is None:
            obj._grab_dialogue_frame = lambda: (frame, (0, 0, 960, 540))
            obj._run_detector = lambda _: [(box, .99) for box in by_box]
        else:
            detections = []
            def detect(image, *, size):
                detections.append(1)
                return [(box, .99) for box in by_box]
            scope = object()
            obj._target.bounds = lambda: (0, 0, 960, 540)
            obj._capture = SimpleNamespace(grab=lambda region: frame)
            obj._detector_factory = lambda: SimpleNamespace(
                detect_text=detect, close=lambda: None, ocr_worker_scope=lambda: scope if detection else None,
            )
        assert all(obj._locate_subtitles(lines).boxes)
    thread = Thread(target=obj._translate, daemon=True)
    thread.start()
    events = []
    for i, line in enumerate(lines):
        stream = "menu" if i and mode == "dual" else "story"
        events.extend([event(f"w{i}", n, line, stream) for n in range(1, 5)])
    partials = []
    try:
        start = ms()
        submit(obj, events)
        submitted = ms()
        while ms()-start < 60000:
            sub = obj.poll()
            if not sub:
                sleep(.001)
                continue
            items = [sub,*sub.extra]
            actual = [it.source for it in items]
            if sub.is_partial:
                assert set(actual) <= set(lines)
                partials.append(ms()-start)
                continue
            if set(actual) != set(lines):
                continue
            end = ms()
            counts = obj.hook_diagnostics()["counts"]
            assert counts["received"] == len(events)
            assert counts["ignored_widget"] == 3*len(lines)
            assert len(proxy.starts) == counts["model_call"] + counts.get("retry",0)
            if cache is not None:
                assert all(it.box for it in items)
                assert len(reads) == 1 if cache else len(reads) >= 2
                if detection is not None:
                    assert len(detections) == 1 if detection else len(detections) >= 2
            return dict(submit=submitted-start, queue=proxy.starts[0]-start,
                        first=partials[0] if partials else None, total=end-start,
                        calls=len(proxy.starts), retries=counts.get("retry",0),
                        cache=counts.get("cache_hit",0), ignored=counts["ignored_widget"],
                        output=[(it.source,it.translation,it.box) for it in items])
        raise TimeoutError((mode, obj.hook_diagnostics()["counts"]))
    finally:
        obj.close()
        thread.join(3)
        assert not thread.is_alive()


def main():
    integrated = "--integrated" in sys.argv
    prefix = "integrated-hook" if integrated else "hook"
    report = []
    for flow in ("pivot", "direct"):
        settings = OCRSettings(flow=flow, history_turns=0, qwen_temperature=0.0, qwen_context=3000,
                               qwen_backend="vulkan", qwen_quant="Q4_K_M", qwen_speculative="eagle3_v3")
        client = LiveModelClient(ocr_settings=settings)
        try:
            for mode in ("single", "burst", "dual"):
                rows = [[],[]]
                pairs = PAIRS[:2] + PAIRS[2:] * 4 if integrated else PAIRS
                for i, lines in enumerate(pairs):
                    first = (i + max(0, i-2)//10) % 2 if integrated else i%2
                    for j in (first, 1-first):
                        with nullcontext() if integrated else trial(j):
                            row = replay(client, flow=="direct", mode, lines, j if integrated else None)
                        rows[j].append(row)
                    assert rows[0][-1]["output"] == rows[1][-1]["output"], (mode,i)
                    if integrated:
                        for key in ("calls", "retries", "cache", "ignored"):
                            assert rows[0][-1][key] == rows[1][-1][key]
                if flow == "direct":
                    assert client.last_qwen_engine == "cpp-eagle3", client.last_qwen_engine
                (OUT/f"{prefix}-{flow}-{mode}.json").write_text(json.dumps(rows,ensure_ascii=False),encoding="utf8")
                for name, group in zip(("base","trial"), rows):
                    for metric in ("submit","queue","first","total","calls","retries","cache","ignored"):
                        values = [r[metric] for r in group[2:] if r[metric] is not None]
                        if values:
                            report.append([flow,mode,name,metric,len(values),*summary(values)])
                print(flow,mode,[(summary([r["total"] for r in g[2:]]),
                                 sum(r["first"] is not None for r in g[2:])) for g in rows],flush=True)
                table(f"{prefix}.csv","flow mode variant metric n p50 p95",report)
        finally:
            client.close()


if __name__ == "__main__":
    main()
