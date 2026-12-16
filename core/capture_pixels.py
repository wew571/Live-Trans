"""Convert Windows capture buffers without retaining the mapped texture."""
from functools import cache

import numpy as np


@cache
def _opencv():
    # The desktop app can run without the OCR worker's OpenCV installation.
    try:
        import cv2
    except (ImportError, OSError):
        return None
    return cv2


def capture_bgr(pixels: np.ndarray) -> np.ndarray:
    """Copy a BGRA frame or strided crop into independent, contiguous BGR."""
    if pixels.dtype == np.uint8 and pixels.shape[2] == 4 and pixels.size:
        cv = _opencv()
        if cv is not None:
            height, width = pixels.shape[:2]
            # Small strips avoid OpenCV's large parallel jobs while the game
            # is running. Never change process-wide OpenCV thread settings.
            rows = max(1, 65536 // width)
            result = np.empty((height, width, 3), dtype=np.uint8)
            try:
                for y in range(0, height, rows):
                    cv.cvtColor(pixels[y:y + rows], cv.COLOR_BGRA2BGR, result[y:y + rows])
                return result
            except cv.error:
                pass
    # Even a 1x1 BGRA slice can be contiguous and still alias captured memory.
    return pixels[:, :, :3].copy(order="C")
