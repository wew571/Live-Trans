"""Measure end-to-end local packaging including JSON and verify pixel round trips."""
import base64
import json
import sys
from support import (COLUMNS, LiveModelClient, cv2, ms, np, shots, stats, table, summary)
from codec import LEVEL1, adaptive, use_default
from core.live.live_translation import _vision_text_regions_with_members


def main(profile):
    frames = shots()
    small = []
    client = LiveModelClient()
    try:
        for img in frames:
            regions = _vision_text_regions_with_members(client.detect_text(img), "dialogue")
            for (x, y, r, b), _ in regions:
                pad = max(2, min(12, (b-y)//5))
                small.append(img[max(0, y-pad):b+pad, max(0, x-pad):r+pad])
    finally:
        client.close()
    assert small
    encode = (cv2.imencode, adaptive(cv2.imencode))
    rows = []
    for case, images in (("regions", small), ("wide", [im[-160:, :960] for im in frames]),
                         ("full", frames)):
        pair = [[], []]
        sizes = [[], []]
        for i in range(-3, len(images)):
            image = images[i % len(images)]
            for j in (i % 2, 1 - i % 2):
                start = ms()
                ok, data = encode[j](".png", np.ascontiguousarray(image), LEVEL1)
                url = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
                body = json.dumps({"url": url}).encode()
                elapsed = ms()-start
                assert ok and np.array_equal(cv2.imdecode(data, cv2.IMREAD_COLOR), image)
                if i >= 0:
                    pair[j].append(elapsed)
                    sizes[j].append(len(body))
        row = [case, len(images), sum(map(use_default, images)), *stats(pair),
               *summary(sizes[0]), *summary(sizes[1])]
        rows.append(row)
        print(row, flush=True)
        table("packing-" + profile + ".csv", "case n switched " + COLUMNS +
              " base_bytes50 base_bytes95 trial_bytes50 trial_bytes95", rows)


if __name__ == "__main__":
    main(sys.argv[1])
