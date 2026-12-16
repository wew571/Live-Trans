"""Run existing regression cases under the P6 trial and alternate PNG options."""
from unittest.mock import patch
import pytest
from hook_trial import trial
import cv2

encode = cv2.imencode


def default_png(ext, image, params=None):
    if ext == ".png" and params == [cv2.IMWRITE_PNG_COMPRESSION, 1]:
        return encode(ext, image)
    return encode(ext, image, params or [])


if __name__ == "__main__":
    with trial(), patch.object(cv2, "imencode", default_png):
        raise SystemExit(pytest.main(["-q", "tests/live/test_live_text_hook.py",
            "tests/hook/test_text_cleaner.py", "tests/live/test_live_vision_flow.py",
            "tests/translation/test_live_qwen.py"]))
