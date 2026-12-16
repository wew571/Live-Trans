"""A/B and B/A with the same input images. Labels 'default' mean adaptive here."""
import json
import sys
from support import HERE, OUT, cv2, table
from codec import THRESHOLD
import vision
from png_bench import render


def large_text(line):
    # Generate a high DPI fixture on both sides before any timing starts.
    return cv2.resize(render(line), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)


def main(cases):
    vision.live_models._WORKER = HERE / "adaptive_worker.py"
    vision.render = large_text
    for i, variants in enumerate((("base", "default"), ("default", "base"))):
        for case in cases:
            for variant in variants:
                vision.run(case, variant, i)
    report(cases)


def report(cases):
    vision.report(cases, range(2))
    counts = []
    for case in cases:
        for i in range(2):
            sides = [json.loads((OUT / f"vision-{case}-{v}-{i}.json").read_text("utf8"))
                     for v in ("base", "default")]
            switched = changed = empty = 0
            for a, b in zip(*sides, strict=True):
                empty += not a["result"][1]
                assert a["posts"] == b["posts"] == 1
                eligible = a["shape"][0] * a["shape"][1] >= THRESHOLD
                switched += eligible
                changed += a["png_bytes"] != b["png_bytes"]
                if not eligible:
                    assert a["png_bytes"] == b["png_bytes"]
            assert switched and changed
            counts.append([case, i, len(sides[0]), switched, changed, empty])
    table("vision_counts.csv", "case round pairs switched changed_bytes empty_pairs", counts)


if __name__ == "__main__":
    main(sys.argv[1:] or vision.CASES)
