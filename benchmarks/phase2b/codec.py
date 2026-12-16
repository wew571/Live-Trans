"""P5.2 fixed hypothesis. Never resize or quantize inside the codec."""
from support import cv2

LEVEL1 = [int(cv2.IMWRITE_PNG_COMPRESSION), 1]
THRESHOLD = 65536


def use_default(frame):
    return frame.shape[0] * frame.shape[1] >= THRESHOLD


def adaptive(encode):
    def wrapped(ext, frame, params=None):
        if ext == ".png" and params == LEVEL1 and use_default(frame):
            return encode(ext, frame)
        return encode(ext, frame, params or [])
    return wrapped
