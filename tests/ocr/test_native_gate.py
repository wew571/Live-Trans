"""Check optional DLL selection and compare native kernels against the live fallback."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from core.ocr import live_ocr_gate as gate
from core.ocr import native_gate


def test_missing_broken_or_incompatible_dll_uses_numpy(tmp_path, monkeypatch):
    missing = tmp_path / "missing.dll"
    assert native_gate.load_native_gate(missing) is None
    monkeypatch.setattr(native_gate.sys, "platform", "win32")
    for library in (SimpleNamespace(), SimpleNamespace(ocr_gate_abi=Mock(return_value=2)),
                    SimpleNamespace(ocr_gate_abi=Mock(return_value=1))):
        monkeypatch.setattr(native_gate.ct, "CDLL", Mock(return_value=library))
        assert native_gate.load_native_gate(missing) is None


def test_unsupported_arrays_use_numpy_without_entering_dll(monkeypatch):
    library = Mock()
    monkeypatch.setattr(gate, "_native", native_gate.NativeGate(library))
    image = np.zeros((5, 6, 4), dtype=np.uint8)
    changed = image.copy()
    changed[0, 0, 3] = 255
    assert gate.CropOcrGate()._different(image, changed)
    assert not gate._stroke_edge_mask(changed, 40).any()
    single = np.zeros((1, 4, 3), dtype=np.uint8)
    assert gate._stroke_edge_mask(single, 40).shape == (0, 3)
    empty = np.zeros((0, 3), dtype=bool)
    assert gate._stroke_similarity(empty, empty) == (0, 0)
    library.different.assert_not_called()
    library.edge_mask.assert_not_called()
    library.similarity.assert_not_called()


@pytest.mark.skipif(gate._native is None, reason="Build the Windows x64 OCR DLL to exercise native parity")
def test_native_gate_matches_numpy_on_strided_frames_and_thresholds(monkeypatch):
    accelerator = gate._native
    rng = np.random.default_rng(19)
    frame = rng.integers(0, 256, size=(69, 143, 3), dtype=np.uint8)
    for view in (frame, frame[:, ::-1], frame[::2, 5:129:2], frame[:2, :2]):
        for delta in (0, 1, 8, 9):
            other = view.copy()
            other[-1, -1, 2] ^= delta
            monkeypatch.setattr(gate, "_native", None)
            mask = gate._stroke_edge_mask(view, 64)
            second = gate._stroke_edge_mask(other, 64)
            changed = gate.CropOcrGate()._different(view, other)
            scores = gate._stroke_similarity(mask, second)
            monkeypatch.setattr(gate, "_native", accelerator)
            np.testing.assert_array_equal(accelerator.edge_mask(view, 64), mask, strict=True)
            assert accelerator.different(view, other, 8) == changed
            assert accelerator.similarity(mask, second) == scores
            assert gate.CropOcrGate()._different(view, other) == changed
