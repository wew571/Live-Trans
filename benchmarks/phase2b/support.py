"""Benchmark process only. Reuse 2A fixtures without writing its results."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase2a"))
import common

OUT = common.ROOT / "outputs/phase2b"
OUT.mkdir(parents=True, exist_ok=True)
common.OUT = OUT
from common import ROOT, ms, summary, table
from hook_trial import session, h
from core.settings.ocr_settings import OCRSettings
from core.translation.live_models import LiveModelClient
import numpy as np
import cv2


def shots():
    paths = sorted((ROOT / "outputs").glob("stella_*.png"))
    assert paths
    return [cv2.imread(str(p)) for p in paths]


def stats(pair):
    return [*summary(pair[0]), *summary(pair[1]), *(round(sum(x), 2) for x in pair)]


COLUMNS = "base50 base95 trial50 trial95 base_sum trial_sum"
