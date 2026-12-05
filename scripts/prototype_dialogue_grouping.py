"""PROTOTYPE - throwaway. Compares the current dialogue grouping with same-row merging.

Run: py -3.12 -m scripts.prototype_dialogue_grouping [--translate] [--max-gap 3.0]
Report: outputs/prototype-dialogue-grouping/index.html
Nothing in the app imports this file.
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core.live.live_translation import LiveTranslationSession, _group_dialogue_lines
from core.settings.ocr_settings import OCRSettings

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "example" / "jp"
OUT = ROOT / "outputs" / "prototype-dialogue-grouping"
DIALOGUE_TOP = 0.75
COLORS = ["#ff4d4d", "#36c5f0", "#2eb67d", "#ecb22e", "#b15cff", "#ff8c1a"]


def merge_same_row(detected, *, max_gap, min_overlap, max_height_ratio, joiner):
    """Join fragments that sit on one text line, then let the current vertical grouping run."""
    rows = []
    for box, text in sorted(detected, key=lambda item: (item[0][0], item[0][1])):
        left, top, right, bottom = box
        height = bottom - top
        for row in rows:
            (row_left, row_top, row_right, row_bottom), row_text = row
            row_height = row_bottom - row_top
            small = min(height, row_height)
            if (
                min(bottom, row_bottom) - max(top, row_top) >= min_overlap * small
                and max(height, row_height) <= max_height_ratio * small
                and left - row_right <= max_gap * small
            ):
                row[0] = (row_left, min(top, row_top), max(right, row_right), max(bottom, row_bottom))
                row[1] = row_text + joiner + text
                break
        else:
            rows.append([box, text])
    return _group_dialogue_lines([tuple(row) for row in rows])


def _ocr_all(paths, cache_path):
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    missing = [path for path in paths if path.name not in cache]
    if missing:
        from core.translation.live_models import LiveModelClient

        client = LiveModelClient(ocr_settings=OCRSettings.load(ROOT))
        try:
            for path in missing:
                image = Image.open(path).convert("RGB")
                top = int(image.height * DIALOGUE_TOP)
                tile = np.ascontiguousarray(np.array(image.crop((0, top, image.width, image.height))))
                cache[path.name] = {"top": top, "raw": [[list(box), text] for box, text in client.ocr(tile)]}
                print("OCR", path.name, len(cache[path.name]["raw"]), "boxes")
        finally:
            client.close()
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


def _draw(path, top, groups, target):
    image = Image.open(path).convert("RGB")
    image = image.crop((0, top, image.width, image.height))
    draw = ImageDraw.Draw(image)
    for index, (box, _) in enumerate(groups):
        draw.rectangle(box, outline=COLORS[index % len(COLORS)], width=4)
    image.save(target)


def _translator():
    from core.translation.live_models import LiveModelClient

    settings = OCRSettings.load(ROOT)
    rules = settings.qwen_rule.text if settings.qwen_rule else ""
    client = LiveModelClient(ocr_settings=settings)

    def translate(text):
        return client.translate_contextual(
            LiveTranslationSession._normalize(text, True), role="dialogue", rules=rules, speaker="", history=(),
        )
    return client, translate


def _rows(groups, translations):
    return "".join(
        f'<li style="border-left:6px solid {COLORS[index % len(COLORS)]}">'
        f"<code>{html.escape(text).replace(chr(10), '<br>')}</code>"
        + (f"<div class=vi>{html.escape(translations[text]).replace(chr(10), '<br>')}</div>" if text in translations else "")
        + "</li>"
        for index, (_, text) in enumerate(groups)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--translate", action="store_true", help="translate changed scenes with the saved Qwen preset")
    parser.add_argument("--all", action="store_true", help="show unchanged scenes too")
    parser.add_argument("--max-gap", type=float, default=4.0, help="horizontal gap, in text heights")
    parser.add_argument("--min-overlap", type=float, default=0.6, help="vertical overlap, as a share of text height")
    parser.add_argument("--max-height-ratio", type=float, default=1.3)
    parser.add_argument("--joiner", default="\u3000")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(IMAGES.glob("*.png"))
    cache = _ocr_all(paths, OUT / "ocr-cache.json")
    client, translate = _translator() if args.translate else (None, None)
    sections, changed = [], 0
    try:
        for number, path in enumerate(paths):
            top = cache[path.name]["top"]
            raw = [(tuple(box), text) for box, text in cache[path.name]["raw"]]
            old = _group_dialogue_lines(raw)
            new = merge_same_row(raw, max_gap=args.max_gap, min_overlap=args.min_overlap,
                                 max_height_ratio=args.max_height_ratio, joiner=args.joiner)
            differs = [text for _, text in old] != [text for _, text in new]
            changed += differs
            if not differs and not args.all:
                continue
            _draw(path, top, old, OUT / f"{number:02d}-old.png")
            _draw(path, top, new, OUT / f"{number:02d}-new.png")
            translations = {}
            if translate and differs:
                for text in {text for _, text in (*old, *new)}:
                    translations[text] = translate(text)
                print("Translated", path.name)
            raw_list = "".join(f"<li><code>{list(box)}</code> {html.escape(text)}</li>" for box, text in raw)
            sections.append(
                f"<section><h2>{number:02d} · {html.escape(path.name)} {'<b>THAY ĐỔI</b>' if differs else ''}</h2>"
                f"<details><summary>OCR thô ({len(raw)} khung)</summary><ul>{raw_list}</ul></details>"
                f"<div class=cols><div><h3>Hiện tại ({len(old)} khung)</h3><img src='{number:02d}-old.png'>"
                f"<ul>{_rows(old, translations)}</ul></div>"
                f"<div><h3>Thử nghiệm ({len(new)} khung)</h3><img src='{number:02d}-new.png'>"
                f"<ul>{_rows(new, translations)}</ul></div></div></section>"
            )
    finally:
        if client is not None:
            client.close()

    settings = html.escape(json.dumps(vars(args), ensure_ascii=False))
    (OUT / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>PROTOTYPE dialogue grouping</title><style>"
        "body{font-family:Segoe UI,sans-serif;background:#15161c;color:#ddd;margin:20px}"
        ".cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}img{width:100%}"
        "ul{list-style:none;padding:0}li{margin:6px 0;padding:4px 8px;background:#20222b}"
        ".vi{color:#00e5ff;margin-top:4px}b{color:#ffb020}section{border-top:1px solid #333;padding-top:8px}"
        f"</style><h1>PROTOTYPE · ghép khung lời thoại</h1><p>{changed}/{len(paths)} cảnh thay đổi · {settings}</p>"
        + "".join(sections),
        encoding="utf-8",
    )
    print(f"{changed}/{len(paths)} scenes changed -> {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
