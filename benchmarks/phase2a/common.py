"""Shared measurement helpers. All changes are confined to benchmark processes."""
import csv
from math import ceil
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/phase2a"
OUT.mkdir(parents=True, exist_ok=True)
PATHS = [str(ROOT/"models/live-runtime"), str(ROOT/"outputs/phase1/cv410")]
sys.path[:0] = [*PATHS, str(ROOT)]
os.environ.update(LIVE_PYTHONPATH=os.pathsep.join(PATHS), LIVE_TIMING_LOG="0",
                  LIVE_TIMING_LOG_PATH="", MANGALENS_OCR_EP="cpu")


def ms():
    return perf_counter()*1000


def summary(values):
    values = sorted(values)
    return [round(values[ceil(p*len(values))-1], 4) for p in (.5, .95)]


def table(name, columns, rows):
    with (OUT/name).open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(columns.split())
        writer.writerows(rows)


def paired(base, trial, count=30):
    assert base() == trial()
    for _ in range(3):
        base()
        trial()
    samples = [[], []]
    for i in range(count):
        for j in (i%2, 1-i%2):
            t = ms()
            (base, trial)[j]()
            samples[j].append(ms()-t)
    return [count, *summary(samples[0]), *summary(samples[1])]
