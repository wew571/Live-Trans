"""Isolate scoring on recorded Tiny/Small results, excluding model time."""
from itertools import product
from combined import baseline
from support import COLUMNS, LiveModelClient, OCRSettings, h, ms, session, shots, stats, table


def main():
    old = baseline()
    texts = ("", "！", "?", "12", "13", "No.", "I cannot go", "I can go", "行く", "行くな",
             "行きません", "行きます", "行き\nます", "１２", "13 tickets", "x"*513, "A\ud800")
    matcher = h._AnchorMatcher()
    for a, b in product(texts, repeat=2):
        assert matcher.score(a, b) == old._anchor_text_similarity(a, b)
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
        rows = []
        for case, data in (("original", samples), ("repeat", [s for s in samples for _ in range(2)]),
                           ("unique", [(*s[:4], tuple(t + chr(0x4e00 + i) for t in s[4]))
                                       for i, s in enumerate(samples)])):
            pair = [[], []]
            for i in range(-2, 20):
                results = []
                for j in (i % 2, 1 - i % 2):
                    obj.clear_context()
                    locate = (old, h)[j].LiveTextHookSession._locate_subtitles
                    outcomes = []
                    start = ms()
                    for frame, region, det, batch, targets in data:
                        obj._anchor_batch = batch
                        outcomes.append(vars(locate(obj, targets)))
                        assert obj._anchor_batch is batch
                    elapsed = ms() - start
                    if i >= 0:
                        pair[j].append(elapsed)
                    results.append(outcomes)
                assert results[0] == results[1]
            row = [case, len(data), len(pair[0]), *stats(pair)]
            print(row, flush=True)
            rows.append(row)
        table("combined-scoring.csv", "case frames runs " + COLUMNS, rows)
    finally:
        obj._anchor_rec = None
        obj.close()
        client.close()


if __name__ == "__main__":
    main()
