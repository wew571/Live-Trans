"""P6.2 only. Scope bounded score caches to one replay and keep P6.4 enabled."""
from contextlib import contextmanager, ExitStack
from functools import lru_cache
from unittest.mock import patch
from itertools import product
from support import (COLUMNS, LiveModelClient, OCRSettings, h, ms, session,
                     shots, stats, table)


@contextmanager
def trial():
    normalize = h._normalize_anchor_text
    score = h._anchor_text_similarity
    redraw = h.is_widget_redraw
    cached_norm = lru_cache(maxsize=128)(normalize)

    def norm(text):
        return cached_norm(text) if len(text) <= 512 else normalize(text)

    @lru_cache(maxsize=256)
    def cached(a, b):
        return float(bool(norm(a))) if a == b else score(a, b)

    def match(a, b):
        return cached(a, b) if max(len(a), len(b)) <= 512 else score(a, b)

    def redraw_fast(old, new, *, same_burst=False):
        if not new.turn_id and "\n" not in old.text and "\n" not in new.text:
            return False
        return redraw(old, new, same_burst=same_burst)

    with ExitStack() as stack:
        for name, fn in (("_normalize_anchor_text", norm), ("_anchor_text_similarity", match),
                         ("is_widget_redraw", redraw_fast)):
            stack.enter_context(patch.object(h, name, fn))
        yield cached.cache_info


def check():
    texts = ["", "！", "?", "12", "13", "No.", "I cannot go", "I can go", "行く", "行くな",
             "行きません", "行きます", "行き\nます", "１２", "13 tickets", "x"*513, "A\ud800"]
    pairs = list(product(texts, repeat=2))
    expected = [h._anchor_text_similarity(*p) for p in pairs]
    with trial() as info:
        assert expected == [h._anchor_text_similarity(*p) for p in pairs]
        assert info().currsize <= 256
    with trial() as info:
        assert info().currsize == 0


def main():
    check()
    obj = session()
    obj._should_locate = lambda: True
    client = LiveModelClient(ocr_settings=OCRSettings(det="tiny", rec="small"))
    obj._ocr_probe_factory = lambda: client
    samples = []
    try:
        for frame in shots():
            region = (0, 0, frame.shape[1], frame.shape[0])
            det = client.detect_text(frame, size="tiny")
            obj._grab_dialogue_frame = lambda: (frame, region)
            obj._run_detector = lambda _: det
            obj._locate_subtitles(("Go", "選択"))
            batch = obj._anchor_batch
            targets = tuple([s for s in batch.lines if s][:6] + ["Go", "選択"])
            samples.append((frame, region, det, batch, targets))

        # Replay recorded P6.4 hits, preserving crop comparisons and real matching.
        def replay(data):
            outcomes = []
            for frame, region, det, batch, targets in data:
                obj._grab_dialogue_frame = lambda: (frame, region)
                obj._run_detector = lambda _: det
                obj._anchor_batch = batch
                outcomes.append(obj._locate_subtitles(targets))
                assert obj._anchor_batch is batch
            return outcomes

        rows = []
        for case, data in (("original", samples), ("repeat", [s for s in samples for _ in range(2)]),
                           # One suffix preserves the <=3 character tiny-label path.
                           ("unique", [(*s[:4], tuple(t + chr(0x4e00 + i) for t in s[4]))
                                       for i, s in enumerate(samples)])):
            pair = [[], []]
            for i in range(-2, 20):
                def measure(j):
                    start = ms()
                    results = replay(data)
                    if i >= 0:
                        pair[j].append(ms() - start)
                    return results
                if i % 2:
                    base = measure(0)
                with trial() as info:
                    candidate = measure(1)
                    cache = info()
                if not i % 2:
                    base = measure(0)
                assert candidate == base
            count = sum(sum(bool(b) for b in out.boxes) for out in base)
            row = [case, len(data), len(pair[0]), count, cache.hits, cache.misses, *stats(pair)]
            rows.append(row)
            print(row, flush=True)
        table("matching.csv", "case frames runs positions hits misses " + COLUMNS, rows)
    finally:
        obj._anchor_rec = None
        obj.close()
        client.close()


if __name__ == "__main__":
    main()
