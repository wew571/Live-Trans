"""Per-crop visual change gate for scheduling OCR."""

import numpy as np


class CropOcrGate:
    """Wait briefly for a changed crop to settle before running OCR.

    Call ``observe`` for every captured crop and ``mark_recognized`` only
    after OCR succeeds. The caller owns synchronization and a gate per crop.
    """

    def __init__(self, *, noise_threshold: int = 8, max_wait: float = 0.12):
        self._noise_threshold = noise_threshold
        self._max_wait = max_wait
        self._recognized = None
        self._previous = None
        self._changed_at = None
        self._ready = False
        self._reference_since = None

    def _different(self, first: np.ndarray, second: np.ndarray) -> bool:
        if first.shape != second.shape:
            return True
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
                    return False
            self._reset_candidate()
            return False
        self._reference_since = None
        if self._changed_at is None:
            self._changed_at = now
        elif (self._ready or not self._different(tile, self._previous)
              or now - self._changed_at >= self._max_wait):
            self._ready = True
        self._previous = tile.copy()
        return self._ready

    def mark_recognized(self, tile: np.ndarray) -> None:
        self._recognized = tile.copy()
        self._reset_candidate()

    def cancel_candidate(self) -> None:
        """Discard any pending change candidate without committing a recognized frame."""
        self._reset_candidate()

    def _reset_candidate(self) -> None:
        self._previous = None
        self._changed_at = None
        self._ready = False
        self._reference_since = None
