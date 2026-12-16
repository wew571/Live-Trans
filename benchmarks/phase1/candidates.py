"""Only loaded in the standalone benchmark processes."""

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


# Frozen pre-P4 operations for paired comparisons.
def _quad(rectangle):
    points = cv2.boxPoints(rectangle)
    left, right = np.split(points[np.argsort(points[:, 0], kind="stable")], 2)
    tl, bl = sorted(left, key=lambda point: point[1])
    tr, br = sorted(right, key=lambda point: point[1])
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _confidence(scores, points):
    height, width = scores.shape
    left, top = np.floor(points.min(axis=0)).astype(int).clip(0, (width - 1, height - 1))
    right, bottom = np.ceil(points.max(axis=0)).astype(int).clip(0, (width - 1, height - 1))
    mask = np.zeros((bottom - top + 1, right - left + 1), dtype=np.uint8)
    cv2.fillConvexPoly(mask, (points - (left, top)).astype(np.int32), 1)
    return cv2.mean(scores[top:bottom + 1, left:right + 1], mask=mask)[0]
