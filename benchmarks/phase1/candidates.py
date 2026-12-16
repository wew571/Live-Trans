"""Only loaded in the standalone benchmark processes."""
from math import ceil, floor

import numpy as np
try:
    import cv2
except (ImportError, OSError):
    cv2 = None


def baseline(frame):
    return np.ascontiguousarray(frame[:, :, :3])


def convert(frame, backend=cv2):
    if (backend is not None and frame.ndim == 3 and frame.shape[2] == 4
            and frame.dtype == np.uint8 and frame.size):
        try:
            return backend.cvtColor(frame, backend.COLOR_BGRA2BGR)
        except backend.error:
            pass
    return baseline(frame)


def quad(rect):
    # Stable order matters for axis-aligned rectangles and tied coordinates.
    a, b, c, d = sorted(cv2.boxPoints(rect), key=lambda p: p[0])
    if a[1] > b[1]:
        a, b = b, a
    if c[1] > d[1]:
        c, d = d, c
    return np.array((a, c, d, b), dtype=np.float32)


def confidence(scores, points):
    h, w = scores.shape
    x, y = points.T
    left, top = max(0, floor(min(x))), max(0, floor(min(y)))
    right, bottom = min(w - 1, ceil(max(x))), min(h - 1, ceil(max(y)))
    mask = np.zeros((bottom - top + 1, right - left + 1), dtype=np.uint8)
    cv2.fillConvexPoly(mask, (points - (left, top)).astype(np.int32), 1)
    return cv2.mean(scores[top:bottom + 1, left:right + 1], mask=mask)[0]
