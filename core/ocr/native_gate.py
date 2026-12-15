"""Optional Windows accelerator for the three pixel operations in live_ocr_gate."""

import ctypes as ct
from pathlib import Path
import sys

import numpy as np


_LIBRARY = Path(__file__).resolve().with_name("live_ocr_gate_v1.dll")


def _bgr(frame: np.ndarray) -> bool:
    return frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 3


class NativeGate:
    def __init__(self, library):
        self._lib = library
        ptr, size = ct.c_void_p, ct.c_size_t
        library.edge_mask.argtypes = [ptr, ptr, size, size, ct.c_uint8]
        library.edge_mask.restype = None
        library.different.argtypes = [ptr, ptr, size, ct.c_uint8]
        library.different.restype = ct.c_bool
        library.similarity.argtypes = [ptr, ptr, size, size, ct.POINTER(ct.c_double)]
        library.similarity.restype = None

    # Return None to select the original NumPy implementation for unsupported inputs.
    # Keep contiguous copies alive until the native call returns, including sliced ROIs.
    def edge_mask(self, frame, threshold):
        if not _bgr(frame) or min(frame.shape[:2]) < 2:
            return None
        if not isinstance(threshold, int) or not 0 <= threshold <= 255:
            return None
        height, width = frame.shape[:2]
        source = np.ascontiguousarray(frame)
        mask = np.empty((height - 1, width - 1), dtype=np.bool_)
        self._lib.edge_mask(source.ctypes.data, mask.ctypes.data, width, height, threshold)
        return mask

    def different(self, first, second, threshold):
        if first.shape != second.shape or not first.size or not _bgr(first) or not _bgr(second):
            return None
        if not isinstance(threshold, int) or not 0 <= threshold <= 255:
            return None
        left = np.ascontiguousarray(first)
        right = np.ascontiguousarray(second)
        return self._lib.different(left.ctypes.data, right.ctypes.data, left.size // 3, threshold)

    def similarity(self, first, second):
        if (first.ndim != 2 or not first.size or first.shape != second.shape
                or first.dtype != np.bool_ or second.dtype != np.bool_):
            return None
        left = np.ascontiguousarray(first)
        right = np.ascontiguousarray(second)
        scores = (ct.c_double * 2)()
        self._lib.similarity(left.ctypes.data, right.ctypes.data, left.shape[1], left.shape[0], scores)
        return tuple(scores)


def load_native_gate(path: Path = _LIBRARY) -> NativeGate | None:
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        return None
    try:
        library = ct.CDLL(str(path))
        library.ocr_gate_abi.argtypes = []
        library.ocr_gate_abi.restype = ct.c_uint32
        if library.ocr_gate_abi() != 1:
            return None
        return NativeGate(library)
    except (OSError, AttributeError):
        # Missing DLL, unsupported architecture or missing exports.
        return None
