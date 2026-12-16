"""P6.6 detection-only stress with a real Tiny detector, no recognition."""
import sys
from detect import LastDetection
from support import LiveModelClient, OCRSettings, cv2, ms, shots, stats, COLUMNS, table


def main(profile):
    client = LiveModelClient(ocr_settings=OCRSettings(det="tiny", rec="small"))
    base = shots()[0]
    rows = []
    def detect(img):
        return client.detect_text(img, size="tiny")
    try:
        for height in (720, 1080, 1440, 2160):
            img = cv2.resize(base, (height * 16 // 9, height))
            for case in ("static", "animated"):
                memo = LastDetection()
                pair = [[], []]
                for i in range(-2, 12):
                    frame = img.copy()
                    if case == "animated":
                        frame[:16, :16] = (i + 2) * 10
                    snapshot = frame.copy()
                    result = []
                    for j in (i % 2, 1 - i % 2):
                        start = ms()
                        boxes = memo.run(frame, snapshot, client.recognition_cache_scope(), detect) if j else detect(frame)
                        elapsed = ms() - start
                        if i >= 0:
                            pair[j].append(elapsed)
                        result.append(boxes)
                    assert result[0] == result[1]
                    if i == -1:
                        memo.hits = 0
                assert memo.hits == (12 if case == "static" else 0)
                row = [height, case, 12, memo.hits, *stats(pair)]
                print(row, flush=True)
                rows.append(row)
                table("resolution-" + profile + ".csv", "height case n hits " + COLUMNS, rows)
    finally:
        client.close()


if __name__ == "__main__":
    main(sys.argv[1])
