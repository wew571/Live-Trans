"""Per-crop visual change gate for scheduling OCR and stroke-persistence warm cancel."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from core.ocr.native_gate import load_native_gate

_native = load_native_gate()


def _stroke_edge_mask(roi: np.ndarray, gradient_threshold: int) -> np.ndarray:
    if _native is not None:
        mask = _native.edge_mask(roi, gradient_threshold)
        if mask is not None:
            return mask
    y = np.empty(roi.shape[:2], dtype=np.int16)
    tmp = np.empty_like(y)
    np.add(roi[:, :, 0], roi[:, :, 2], out=y, dtype=np.int16)
    np.left_shift(roi[:, :, 1], 1, out=tmp, dtype=np.int16)
    np.add(y, tmp, out=y)
    np.right_shift(y, 2, out=y)
    base = y[:-1, :-1]
    diff = tmp[:-1, :-1]
    np.subtract(y[:-1, 1:], base, out=diff)
    np.abs(diff, out=diff)
    mask = diff >= gradient_threshold
    np.subtract(y[1:, :-1], base, out=diff)
    np.abs(diff, out=diff)
    mask |= diff >= gradient_threshold
    return mask


class TextStrokeSignature:
    """Glyph-stroke persistence gate anchored on detected text boxes."""

    def __init__(
        self,
        frame_shape: tuple[int, ...],
        entries: tuple[tuple[int, int, int, int, np.ndarray], ...],
        total_ref_pixels: int,
        *,
        gradient_threshold: int,
        shake_radius: int,
        min_recall: float,
        check_interval: float,
    ):
        self._frame_shape = frame_shape
        self._entries = entries
        self._total_ref_pixels = total_ref_pixels
        self._gradient_threshold = gradient_threshold
        self._shake_radius = max(0, int(shake_radius))
        self._min_recall = float(min_recall)
        self._check_interval = float(check_interval)
        self._last_check: float | None = None
        self._misses = 0

    @classmethod
    def from_boxes(
        cls,
        frame: np.ndarray,
        boxes: Sequence[tuple[int, int, int, int]],
        *,
        gradient_threshold: int = 40,
        shake_radius: int = 3,
        min_stroke_pixels: int = 16,
        min_recall: float = 0.55,
        check_interval: float = 0.08,
    ) -> TextStrokeSignature | None:
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3 or not boxes:
            return None
        height, width = frame.shape[:2]
        entries: list[tuple[int, int, int, int, np.ndarray]] = []
        total_ref_pixels = 0
        for x1, y1, x2, y2 in boxes:
            cx1 = max(0, min(width, int(x1)))
            cy1 = max(0, min(height, int(y1)))
            cx2 = max(0, min(width, int(x2)))
            cy2 = max(0, min(height, int(y2)))
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                continue
            mask = _stroke_edge_mask(frame[cy1:cy2, cx1:cx2], gradient_threshold)
            count = int(np.count_nonzero(mask))
            if count > 0:
                entries.append((cx1, cy1, cx2, cy2, mask))
                total_ref_pixels += count
        if not entries or total_ref_pixels <= 0 or total_ref_pixels < min_stroke_pixels:
            return None
        return cls(
            frame.shape,
            tuple(entries),
            total_ref_pixels,
            gradient_threshold=gradient_threshold,
            shake_radius=shake_radius,
            min_recall=min_recall,
            check_interval=check_interval,
        )

    def recall(self, frame: np.ndarray) -> float:
        if frame.shape != self._frame_shape:
            return 0.0
        height, width = self._frame_shape[:2]
        r = self._shake_radius
        matched = 0
        for cx1, cy1, cx2, cy2, ref_mask in self._entries:
            rh, rw = ref_mask.shape
            if r == 0:
                dilated_curr = _stroke_edge_mask(frame[cy1:cy2, cx1:cx2], self._gradient_threshold)
            else:
                px1 = max(0, cx1 - r)
                py1 = max(0, cy1 - r)
                px2 = min(width, cx2 + r)
                py2 = min(height, cy2 + r)
                curr_mask = _stroke_edge_mask(frame[py1:py2, px1:px2], self._gradient_threshold)
                ox = cx1 - px1
                oy = cy1 - py1
                mh, mw = curr_mask.shape
                horiz = curr_mask.copy()
                for d in range(1, min(r + 1, mw)):
                    horiz[:, d:] |= curr_mask[:, :-d]
                    horiz[:, :-d] |= curr_mask[:, d:]
                src_v = horiz[:, ox:ox + rw]
                vert = src_v.copy()
                for d in range(1, min(r + 1, mh)):
                    vert[d:, :] |= src_v[:-d, :]
                    vert[:-d, :] |= src_v[d:, :]
                dilated_curr = vert[oy:oy + rh, :]
            matched += int(np.count_nonzero(ref_mask & dilated_curr))
        return matched / self._total_ref_pixels

    def should_cancel(self, frame: np.ndarray, now: float) -> bool:
        if frame.shape != self._frame_shape:
            return True
        if self._last_check is not None and now - self._last_check < self._check_interval:
            return False
        self._last_check = now
        if self.recall(frame) < self._min_recall:
            self._misses += 1
            return self._misses >= 2
        self._misses = 0
        return False


def _dilate1(mask: np.ndarray) -> np.ndarray:
    dilated = mask.copy()
    if mask.shape[1] > 1:
        dilated[:, 1:] |= mask[:, :-1]
        dilated[:, :-1] |= mask[:, 1:]
    if mask.shape[0] > 1:
        dilated[1:, :] |= mask[:-1, :]
        dilated[:-1, :] |= mask[1:, :]
    return dilated


def _stroke_similarity(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """Return (symmetric 1px-dilated recall, column-occupancy IoU) for two edge masks."""
    if _native is not None:
        scores = _native.similarity(first, second)
        if scores is not None:
            return scores
    first_count = int(np.count_nonzero(first))
    second_count = int(np.count_nonzero(second))
    if first_count == 0 or second_count == 0:
        return 0.0, 0.0
    r_12 = int(np.count_nonzero(first & _dilate1(second))) / first_count
    r_21 = int(np.count_nonzero(second & _dilate1(first))) / second_count
    cols_1 = first.any(axis=0)
    cols_2 = second.any(axis=0)
    col_union = int(np.count_nonzero(cols_1 | cols_2))
    col_iou = (int(np.count_nonzero(cols_1 & cols_2)) / col_union) if col_union else 0.0
    return min(r_12, r_21), col_iou


class CropOcrGate:
    """Wait briefly for a changed crop to settle before running OCR.

    Call ``observe`` for every captured crop and ``mark_recognized`` only
    after OCR succeeds. The caller owns synchronization and a gate per crop.
    """

    def __init__(
        self,
        *,
        noise_threshold: int = 8,
        max_wait: float = 0.12,
        stroke_threshold: int = 64,
        stroke_min_pixels: int = 24,
        stroke_stable_iou: float = 0.95,
    ):
        self._noise_threshold = noise_threshold
        self._max_wait = max_wait
        self._stroke_threshold = stroke_threshold
        self._stroke_min_pixels = stroke_min_pixels
        self._stroke_stable_iou = stroke_stable_iou
        self._recognized = None
        self._recognized_strokes: np.ndarray | None = None
        self._previous = None
        self._previous_strokes: np.ndarray | None = None
        self._changed_at = None
        self._ready = False
        self._reference_since = None

    def _stroke_mask(self, tile: np.ndarray) -> np.ndarray | None:
        if tile.ndim != 3 or tile.shape[2] < 3 or tile.shape[0] < 16 or tile.shape[1] < 32:
            return None
        return _stroke_edge_mask(tile, self._stroke_threshold)

    def _strokes_stable_over_motion(self, tile: np.ndarray) -> bool:
        """Fast-settle when high-contrast glyph strokes are stable despite moving background."""
        curr = self._stroke_mask(tile)
        if curr is None:
            return False
        prev = self._previous_strokes
        if prev is None and self._previous is not None and self._previous.shape == tile.shape:
            prev = self._stroke_mask(self._previous)
        self._previous_strokes = curr
        if prev is None or prev.shape != curr.shape:
            return False
        if int(np.count_nonzero(curr)) < self._stroke_min_pixels or int(np.count_nonzero(prev)) < self._stroke_min_pixels:
            return False
        sym_recall, col_iou = _stroke_similarity(curr, prev)
        if sym_recall < self._stroke_stable_iou or col_iou < self._stroke_stable_iou:
            return False
        # Require that strokes actually changed relative to the recognized reference
        # (so an animated background behind unchanged text does not fast-trigger OCR).
        ref = self._recognized_strokes
        if ref is None and self._recognized is not None and self._recognized.shape == tile.shape:
            ref = self._stroke_mask(self._recognized)
            self._recognized_strokes = ref
        if ref is not None and ref.shape == curr.shape:
            ref_recall, ref_col_iou = _stroke_similarity(curr, ref)
            if ref_recall >= self._stroke_stable_iou and ref_col_iou >= self._stroke_stable_iou:
                return False
        return True

    def _different(self, first: np.ndarray, second: np.ndarray) -> bool:
        if first.shape != second.shape:
            return True
        if _native is not None:
            changed = _native.different(first, second, self._noise_threshold)
            if changed is not None:
                return changed
        if np.array_equal(first, second):
            return False
        # Keep temporary arrays small while checking every pixel. Subtract
        # the smaller value from the larger one to stay in uint8.
        total = 0
        for row in range(0, first.shape[0], 64):
            first_rows, second_rows = first[row:row + 64], second[row:row + 64]
            if np.array_equal(first_rows, second_rows):
                continue
            difference = np.maximum(first_rows, second_rows)
            np.subtract(difference, np.minimum(first_rows, second_rows), out=difference)
            if difference.max() > self._noise_threshold:
                return True
            total += int(difference.sum())
        return first.shape[0] * first.shape[1] >= 4 and total >= first.size

    @property
    def waiting_for_sample(self) -> bool:
        """Whether an uncommitted visual change needs capture samples."""
        return self._changed_at is not None

    def observe(self, tile: np.ndarray, now: float) -> bool:
        if self._recognized is None:
            return True
        if not self._different(tile, self._recognized):
            if self._changed_at is not None:
                if self._reference_since is None:
                    self._reference_since = now
                if now - self._reference_since < self._max_wait:
                    self._previous = tile.copy()
                    self._previous_strokes = None
                    return False
            self._reset_candidate()
            return False
        self._reference_since = None
        if self._changed_at is None:
            self._changed_at = now
            self._previous_strokes = None
        elif (
            self._ready
            or not self._different(tile, self._previous)
            or now - self._changed_at >= self._max_wait
            or self._strokes_stable_over_motion(tile)
        ):
            self._ready = True
        self._previous = tile.copy()
        return self._ready

    def mark_recognized(self, tile: np.ndarray) -> None:
        self._recognized = tile.copy()
        self._recognized_strokes = None
        self._reset_candidate()

    def cancel_candidate(self) -> None:
        """Discard any pending change candidate without committing a recognized frame."""
        self._reset_candidate()

    def _reset_candidate(self) -> None:
        self._previous = None
        self._previous_strokes = None
        self._changed_at = None
        self._ready = False
        self._reference_since = None
