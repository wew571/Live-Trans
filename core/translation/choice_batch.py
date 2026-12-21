"""Numbered short-line batching and streaming parser for multi-choice Qwen requests."""

from __future__ import annotations

import os
import re
from typing import Sequence

from core.translation.quality import assess_translation

CHOICE_BATCH_MIN = 2
CHOICE_BATCH_MAX = 4
CHOICE_MAX_CHARS = 90

_ITEM_MARKER = re.compile(r"(?:^|\n)\s*\[(\d+)\]\s*")
_TRAILING_PARTIAL_TAG = re.compile(r"(?:^|\n)\s*\[\d*\s*$")
_EMBEDDED_MARKER = re.compile(r"(?:^|\s)\[\d+\]\s")


def is_choice_batch_enabled() -> bool:
    return os.environ.get("LIVE_QWEN_BATCH_CHOICES") != "0"


def can_batch_choices(texts: Sequence[str]) -> bool:
    if not is_choice_batch_enabled() or not (CHOICE_BATCH_MIN <= len(texts) <= CHOICE_BATCH_MAX):
        return False
    for item in texts:
        if not isinstance(item, str):
            return False
        cleaned = item.strip()
        if not cleaned or len(cleaned) > CHOICE_MAX_CHARS or "\n" in cleaned or "\r" in cleaned:
            return False
    return True


def format_choice_batch_prompt(texts: Sequence[str]) -> str:
    count = len(texts)
    numbered = "\n".join(f"[{idx}] {text.strip()}" for idx, text in enumerate(texts, start=1))
    return (
        f"Dịch đúng {count} dòng lựa chọn độc lập dưới đây sang tiếng Việt.\n"
        f"Chỉ trả về đúng {count} dòng đánh số từ [1] đến [{count}], mỗi dòng ứng với một mục, "
        f"không gộp và không bỏ sót dòng nào:\n{numbered}"
    )


def parse_choice_batch_stream(raw: str, count: int) -> dict[int, str]:
    """Extract per-choice partial translations from an in-flight numbered stream."""
    if not isinstance(raw, str) or count < 1 or not raw:
        return {}
    matches = list(_ITEM_MARKER.finditer(raw))
    if not matches:
        return {}
    parsed: dict[int, str] = {}
    for pos, match in enumerate(matches):
        idx = int(match.group(1))
        if not (1 <= idx <= count):
            continue
        end = matches[pos + 1].start() if pos + 1 < len(matches) else len(raw)
        segment = raw[match.end():end]
        if pos + 1 == len(matches):
            segment = _TRAILING_PARTIAL_TAG.sub("", segment)
        cleaned = segment.strip()
        if cleaned:
            parsed[idx - 1] = cleaned
    return parsed


def parse_choice_batch_final(raw: str, sources: Sequence[str]) -> list[str] | None:
    """Validate a completed numbered batch response; return None on any structural/quality mismatch."""
    count = len(sources)
    if not isinstance(raw, str) or count < CHOICE_BATCH_MIN:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    matches = list(_ITEM_MARKER.finditer(stripped))
    if len(matches) != count or matches[0].start() != 0:
        return None
    indices = [int(m.group(1)) for m in matches]
    if indices != list(range(1, count + 1)):
        return None
    outputs: list[str] = []
    for pos, match in enumerate(matches):
        end = matches[pos + 1].start() if pos + 1 < len(matches) else len(stripped)
        item_out = stripped[match.end():end].strip()
        if not item_out or "\n" in item_out or _EMBEDDED_MARKER.search(item_out):
            return None
        if not assess_translation(sources[pos], item_out, complete=True).accepted:
            return None
        outputs.append(item_out)
    return outputs
