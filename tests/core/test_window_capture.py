import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core import window_capture
from core.window_capture import _WindowFrames


@pytest.mark.parametrize("backend", ["opencv", "missing", "error"])
def test_capture_bgr_owns_pixels_for_desktop_and_window(monkeypatch, backend):
    from core import capture_pixels
    from core.live.live_translation import _MssCapture

    if backend == "missing":
        monkeypatch.setattr(capture_pixels, "_opencv", lambda: None)
    elif backend == "error":
        def fail(*args):
            raise ValueError("unsupported layout")
        broken = SimpleNamespace(cvtColor=fail, COLOR_BGRA2BGR=1, error=ValueError)
        monkeypatch.setattr(capture_pixels, "_opencv", lambda: broken)
    else:
        cv = pytest.importorskip("cv2")
        threads = cv.getNumThreads()
    pixels = np.random.default_rng(57).integers(256, size=(123, 931, 4), dtype=np.uint8)
    for crop in (pixels, pixels[:, 4:924], pixels[::-1, ::2], pixels[:1, :1], pixels[:0]):
        desktop = _MssCapture(SimpleNamespace(grab=lambda _: crop))
        result = desktop.grab((0, 0, crop.shape[1], crop.shape[0]))
        np.testing.assert_array_equal(result, crop[:, :, :3], strict=True)
        assert result.flags.c_contiguous and not np.shares_memory(result, pixels)
    frames = _WindowFrames()
    frames.on_frame_arrived(SimpleNamespace(frame_buffer=pixels), None)
    result = frames.grab((0, 0, 931, 123), crop_box=(3, 1, 919, 121))
    np.testing.assert_array_equal(result, pixels[1:121, 3:919, :3], strict=True)
    assert not np.shares_memory(result, pixels)
    if backend == "opencv":
        assert cv.getNumThreads() == threads


def test_window_capture_discards_old_sizes_and_copies_latest_bgr():
    frames = _WindowFrames()
    region = (10, 20, 4, 3)
    assert frames.grab(region) is None

    frames.on_frame_arrived(SimpleNamespace(frame_buffer=np.zeros((2, 4, 4), dtype=np.uint8)), None)
    assert frames.grab(region) is None

    pixels = np.full((3, 4, 4), [1, 2, 3, 255], dtype=np.uint8)
    frames.on_frame_arrived(SimpleNamespace(frame_buffer=pixels), None)
    result = frames.grab(region)
    pixels[:] = 0
    assert result.flags.c_contiguous
    assert result.shape == (3, 4, 3)
    assert tuple(result[0, 0]) == (1, 2, 3)
    assert frames.grab(region) is None

    frames.on_closed()
    with pytest.raises(RuntimeError, match="stopped capturing"):
        frames.grab(region)


def test_window_frames_grab_with_crop_box_copies_only_requested_slice():
    frames = _WindowFrames()
    region = (0, 0, 200, 100)
    pixels = np.arange(100 * 200 * 4, dtype=np.uint8).reshape(100, 200, 4)
    expected = np.ascontiguousarray(pixels[20:50, 10:60, :3])

    frames.on_frame_arrived(SimpleNamespace(frame_buffer=pixels), None)
    result = frames.grab(region, crop_box=(10, 20, 60, 50))
    pixels[:] = 0

    assert result is not None
    assert result.flags.c_contiguous
    assert result.shape == (30, 50, 3)
    assert np.array_equal(result, expected)


def test_window_capture_initializes_win32_prototypes_once():
    if sys.platform != "win32":
        pytest.skip("Win32 only")
    assert window_capture._KERNEL32 is not None
    assert window_capture._DWMAPI is not None
    open_argtypes = window_capture._KERNEL32.OpenProcess.argtypes
    dwm_argtypes = window_capture._DWMAPI.DwmGetWindowAttribute.argtypes
    assert open_argtypes is not None
    assert dwm_argtypes is not None

    exe = window_capture.window_executable(os.getpid())
    assert exe is not None and Path(exe).exists()
    assert os.path.samefile(exe, sys.executable)
    assert window_capture._KERNEL32.OpenProcess.argtypes is open_argtypes
    assert window_capture._DWMAPI.DwmGetWindowAttribute.argtypes is dwm_argtypes
