"""Run existing caller tests with local prototypes, never patch application files."""
import os
import sys
from contextlib import ExitStack
from unittest.mock import patch
import pytest

env = os.environ.copy()
from matching import trial
from codec import LEVEL1, adaptive
from support import cv2, np

TESTS = ["tests/live/test_live_text_hook.py", "tests/live/test_live_vision_flow.py",
         "tests/translation/test_live_qwen.py", "tests/translation/test_live_models.py"]


def main():
    for key in ("LIVE_PYTHONPATH", "LIVE_TIMING_LOG", "LIVE_TIMING_LOG_PATH", "MANGALENS_OCR_EP"):
        if key in env:
            os.environ[key] = env[key]
        else:
            os.environ.pop(key, None)
    encode = adaptive(cv2.imencode)
    for h, w in ((255, 257), (256, 256), (257, 256)):
        image = np.zeros((h, w, 3), dtype=np.uint8)
        ok, data = encode(".png", image, LEVEL1)
        assert ok and np.array_equal(cv2.imdecode(data, cv2.IMREAD_COLOR), image)
        assert np.array_equal(data, cv2.imencode(".png", image, LEVEL1 if h*w < 65536 else [])[1])
    with ExitStack() as stack:
        if "--trial" in sys.argv:
            stack.enter_context(trial())
            stack.enter_context(patch.object(cv2, "imencode", encode))
        return pytest.main(["-q", *TESTS])


if __name__ == "__main__":
    raise SystemExit(main())
