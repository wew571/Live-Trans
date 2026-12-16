"""PNG round-trip and local JSON costs. No resize or changes to the prompt."""
import base64
import json
from common import ROOT, ms, summary, table
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LINES = ("Ready?", "こんにちは。", "Do not go there.", "今日は行けません。", "There are 12 tickets.",
         "明日は何時に来ますか？", "I cannot stay.", "行きます。", "There are 13 tickets.",
         "行きません。", "We should go home now.", "駅の前で待っています。")
OPTIONS = {
    "base": [cv2.IMWRITE_PNG_COMPRESSION, 1],
    "raw": [cv2.IMWRITE_PNG_COMPRESSION, 0],
    "rle": [cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE],
    "default": [],
    "level3": [cv2.IMWRITE_PNG_COMPRESSION, 3],
}


def render(text):
    im = Image.new("RGB", (960, 160), (26, 30, 50))
    ImageDraw.Draw(im).text((40, 46), text, font=ImageFont.truetype("msgothic.ttc", 42), fill="white")
    return np.ascontiguousarray(np.asarray(im)[:, :, ::-1])


def bench():
    rows = []
    frames = [("dialogue", [render(t) for t in LINES])]
    shots = sorted((ROOT/"outputs").glob("stella_*.png"))
    if shots:
        imgs = [cv2.imread(str(path)) for path in shots]
        frames.append(("game_roi", [a[-160:, :960] for a in imgs]))
        frames.append(("game_full", imgs))
    for group, images in frames:
        stats = {name: [] for name in OPTIONS}
        names = list(stats)
        for i in range(-3, max(32, len(images))):
            img = images[i%len(images)]
            for name in names[i%len(names):] + names[:i%len(names)]:
                t = ms()
                frame = np.ascontiguousarray(img)
                a = ms()
                ok, buf = cv2.imencode(".png", frame, OPTIONS[name])
                b = ms()
                data = base64.b64encode(buf).decode("ascii")
                c = ms()
                body = json.dumps({"url": "data:image/png;base64," + data}, ensure_ascii=False).encode()
                d = ms()
                assert ok
                np.testing.assert_array_equal(cv2.imdecode(buf, cv2.IMREAD_COLOR), img, strict=True)
                if i >= 0:
                    stats[name].append((a-t, b-a, c-b, d-c, d-t, len(body)))
        for name, samples in stats.items():
            row = [group, name, len(samples), *[x for metric in zip(*samples) for x in summary(metric)]]
            rows.append(row)
            print(group, name, row[-4:], flush=True)
    table("png.csv", "input codec n copy50 copy95 png50 png95 b6450 b6495 json50 json95 total50 total95 bytes50 bytes95", rows)


if __name__ == "__main__":
    bench()
