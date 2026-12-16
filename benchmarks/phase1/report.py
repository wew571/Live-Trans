"""Aggregate only complete, aligned replay runs. No game or translation text in CSV."""
import csv
import json
from math import ceil
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs/phase1"


def stats(data):
    data = sorted(data)
    return [round(data[ceil(p*len(data))-1], 4) for p in (.5, .95)]


def read(name):
    return [json.loads(x) for x in (OUT/(name+".jsonl")).read_text("utf8").splitlines()]


def load(label, flow, size, cpu_only):
    stem = f"{label}-{flow}-{size}"
    rows = read(stem)
    assert len(rows) == 23, stem
    for row, ocr in zip(rows, read(stem+"-ocr"), strict=True):
        assert row["ocr_calls"] == row["model_calls"] == 1, stem
        assert ocr["provider"] == "CPUExecutionProvider"
        assert ocr["cv"] == "4.10.0"
        if cpu_only:
            assert len(ocr["affinity"]) <= 2
        if flow == "direct":
            assert row["engine"] == "cpp-eagle3"
        row.update(ocr)
    if flow == "pivot":
        for key in ["live-translate-en-vi", "translate-ja-en"]:
            if cpu_only:
                assert rows[-1][key][0] == "cpu", rows[-1][key]
            else:
                assert rows[-1][key] == ["cuda", "float16"]
    return rows


def replay(rounds, name_tag, cpu_only=False, sizes=(1280, 1920)):
    summaries = []
    resources = []
    for flow in (("pivot",) if cpu_only else ("pivot", "direct")):
        for size in sizes:
            groups = [[load(v+str(i), flow, size, cpu_only) for i in rounds] for v in ("base", "trial")]
            for a, b in zip(*groups):
                assert [r["output"] for r in a] == [r["output"] for r in b], (flow, size)
            for name, sessions in zip(("base", "trial"), groups):
                rows = [r for session in sessions for r in session[3:]]
                metrics = ["capture", "pre", "det", "post", "rec_crop", "ocr", "model", "total", "parent_cpu"]
                if flow == "direct":
                    metrics.append("first")
                for key in metrics:
                    summaries.append([flow, size, name, key, len(rows), *stats([r[key] for r in rows]),
                                      round(sum(r[key] for r in rows)/len(rows), 3)])
                for i, s in zip(rounds, sessions):
                    resources.append([flow, size, name, i, round(s[0]["elapsed"]), round(s[2]["rss_mib"]),
                                      s[2].get("gpu_mib"), *stats([r["total"] for r in s[3:]])])
    with (OUT/f"resources-{name_tag}.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["flow", "width", "variant", "round", "cold_ms", "rss_mib", "gpu_mib", "p50", "p95"])
        w.writerows(resources)
    with (OUT/f"replay-{name_tag}.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["flow", "width", "variant", "metric_ms", "n", "p50", "p95", "mean"])
        w.writerows(summaries)


def kernels(prefix="kernels"):
    with (OUT/f"{prefix}.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["opencv", "case", "n", "base_p50", "base_p95", "trial_p50", "trial_p95", "trial_first_ms"])
        for path in sorted(OUT.glob(f"{prefix}-*.json")):
            data = json.loads(path.read_text("utf8"))
            for key, pairs in data["pairs"].items():
                a, b = zip(*pairs)
                w.writerow([data["info"]["opencv"], key, len(a), *stats(a), *stats(b),
                            data["first_lookup"].get(key, "")])


if __name__ == "__main__":
    if "--stage" in sys.argv:
        stage = sys.argv[sys.argv.index("--stage")+1]
        if stage not in ("p0", "p2", "p4"):
            raise SystemExit("Expected --stage p0, p2 or p4")
        if stage == "p0":
            replay([11, 12], stage)
        elif stage == "p2":
            replay([21, 22], stage, sizes=(1280,))
            if "--repeat" in sys.argv:
                replay([23, 24], "p2-repeat", sizes=(1280,))
                replay([21, 22, 23, 24], "p2-all", sizes=(1280,))
        elif stage == "p4":
            replay([41, 42], stage)
            if "--cpu" in sys.argv:
                replay([51, 52], "integrated-cpu", True)
        kernels(stage)
        sys.exit()
    replay([1, 2], "default")
    if "--single" in sys.argv:
        replay([3, 4], "single")
    if "--cpu" in sys.argv:
        replay([5, 6], "cpu", True)
    if "--repeat" in sys.argv:
        replay([7, 8], "repeat", sizes=(1280,))
        replay([3, 4, 7, 8], "small-all", sizes=(1280,))
    kernels()
