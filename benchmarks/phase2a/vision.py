"""Paired Vision replay from detector input to final translation."""
import json
import os
from pathlib import Path
import subprocess
import sys
from common import OUT, ms, summary, table
from png_bench import LINES, render
import psutil
from core.settings.ocr_settings import OCRSettings
from core.translation import live_models
from core.live.live_translation import _vision_text_regions_with_members

live_models._WORKER = Path(__file__).with_name("vision_worker.py")
CASES = ("q4", "q4fast", "q5", "q5fast")


def run(case, variant, round_id):
    stem = f"vision-{case}-{variant}-{round_id}"
    log = OUT/(stem+".jsonl")
    log.write_text("", encoding="utf8")
    os.environ.update(A2_LOG=str(log), A2_CODEC=variant)
    settings = OCRSettings(flow="direct", qwen_context=2500, history_turns=0, qwen_temperature=0,
                           qwen_backend="vulkan", qwen_vision=True, qwen_vision_fast=case.endswith("fast"),
                           qwen_quant="Q4_K_M" if case.startswith("q4") else "UD-Q5_K_XL")
    client = live_models.LiveModelClient(ocr_settings=settings)
    rows = []
    try:
        for i, line in enumerate(LINES):
            frame = render(line)
            partial = []
            start = ms()
            boxes = client.detect_text(frame)
            regions = _vision_text_regions_with_members(boxes, "dialogue")
            image = frame
            if regions:
                (x1, y1, x2, y2), _ = regions[0]
                pad = max(2, min(12, (y2-y1)//5))
                image = frame[max(0,y1-pad):y2+pad, max(0,x1-pad):x2+pad]
            t = ms()
            result = client.translate_image(image, role="dialogue", rules="", speaker="", history=(),
                                            on_partial=lambda _: partial.append(ms()))
            end = ms()
            row = dict(det=t-start, total=end-start, first=partial[0]-start if partial else None,
                       image=end-t, shape=list(image.shape), regions=len(regions), result=result)
            if i == 1:
                parent = psutil.Process()
                row["rss"] = round(sum(p.memory_info().rss for p in [parent,*parent.children(recursive=True)])/2**20)
                try:
                    row["gpu"] = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used",
                        "--format=csv,noheader,nounits"],text=True,timeout=5).strip()
                except (OSError, subprocess.SubprocessError):
                    row["gpu"] = None
            rows.append(row)
    finally:
        client.close()
    events = [json.loads(x) for x in log.read_text("utf8").splitlines()]
    for row, event in zip(rows, events, strict=True):
        row.update(event)
        row["outside"] = row["image"]-row["worker"]
    (OUT/(stem+".json")).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    print(stem,summary([r["total"] for r in rows[2:]]), flush=True)


def report(cases, rounds):
    data, cold = [], []
    for case in cases:
        groups = {v: [] for v in ("base","default")}
        for i in rounds:
            pair = []
            for v, group in groups.items():
                rows = json.loads((OUT/f"vision-{case}-{v}-{i}.json").read_text("utf8"))
                assert len(rows) == len(LINES)
                cold.append([case,v,i,round(rows[0]["total"]),rows[1]["rss"],rows[1]["gpu"]])
                pair.append([(r["shape"], r["result"]) for r in rows])
                group.extend(rows[2:])
            assert pair[0] == pair[1], (case,i)
        for v, group in groups.items():
            for key in ("total","first","det","image","worker","outside","png","base64","json","send",
                        "png_bytes","prompt_ms","predicted_ms","prompt_n","predicted_n","posts"):
                values = [r[key] for r in group if r[key] is not None]
                if values:
                    data.append([case,v,key,len(values),*summary(values)])
    table("vision.csv","case variant metric n p50 p95",data)
    table("vision_cold.csv","case variant round cold_ms rss_mib gpu_mib",cold)


if __name__ == "__main__":
    cases = sys.argv[1:] or CASES
    for i, variants in enumerate([("base","default"),("default","base")]):
        for case in cases:
            for variant in variants:
                run(case,variant,i)
    report(cases, range(2))
