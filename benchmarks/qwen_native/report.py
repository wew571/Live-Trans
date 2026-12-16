"""Validate matched inputs, export per-turn evidence and report nearest-rank percentiles."""
import csv
import json
import sys
from math import ceil
from pathlib import Path

OUT = Path("outputs/native7")


def pair(values):
    values = sorted(values)
    return "/".join(f"{values[ceil(p * len(values))-1]:.2f}" for p in (.50, .95))


def report(combined=False, long=False):
    records = []
    prefix = "v" if combined else ""
    modes = ("http", "native", "eagle", "combined") if combined else ("http", "native", "eagle")
    labels = ["long"] if long else [prefix + str(i) for i in range(1, 4)]
    reference = json.loads((OUT / f"http-{labels[0]}.json").read_text("utf8"))["rows"]
    for mode in modes:
        warm, probes = [], []
        for trial, label in enumerate(labels, 1):
            data = json.loads((OUT / f"{mode}-{label}.json").read_text("utf8"))
            assert data["mode"] == mode and len(data["rows"]) == len(reference) == (11 if long else 23)
            probes.extend(data["health"])
            rows = data["rows"]
            for row, original in zip(rows, reference):
                assert row["index"] == original["index"]
                assert row["ids"] == original["ids"]
                assert row["input"] == row["cache_n"] + row["prompt_n"]
                assert row["cache_n"] == original["cache_n"]
                row["residual"] = row["total"] - row["prompt_ms"] - row["predicted_ms"]
                records.append(dict(mode=mode, trial=trial, startup=data["startup"], **row))
            warm.extend(rows[3:])
            print(mode, trial, "startup/first", round(data["startup"]), round(rows[0]["total"]),
                  "total", pair(r["total"] for r in rows[3:]))
        for key in ("prepare", "ttft", "total", "prompt_ms", "predicted_ms", "residual"):
            print(key, pair(r[key] for r in warm))
        print("tokens", sum(r["predicted_n"] for r in warm))
        if mode in ("combined", "eagle"):
            accepted = sum(r.get("draft_n_accepted", 0) for r in warm)
            proposed = sum(r.get("draft_n", 0) for r in warm)
            assert 0 < accepted < proposed
            print("accepted", accepted, "/", proposed)
        print("differences vs HTTP", sorted(set(r["index"] for r in warm
                                                if r["answer"] != reference[r["index"]]["answer"])))
        if probes:
            print("health", pair(probes))
    name = "long.csv" if long else "combined.csv" if combined else "measurements.csv"
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        fields = dict.fromkeys(key for row in records for key in row)
        writer = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    report("--combined" in sys.argv or "--long" in sys.argv, "--long" in sys.argv)
