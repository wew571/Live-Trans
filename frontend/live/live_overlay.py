import ctypes
from ctypes import wintypes
import functools
import math
import os
from pathlib import Path
import struct
import sys
import tkinter as tk
from time import monotonic
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import win32api
import win32con
import win32gui
from win32api import GetSystemMetrics

from core.settings.ocr_settings import (
    DEFAULT_OVERLAY_BG_OPACITY,
    DEFAULT_OVERLAY_FONT_SCALE,
    DEFAULT_OVERLAY_IDLE_TIMEOUT_MS,
    DEFAULT_OVERLAY_TEXT_OUTLINE,
    DEFAULT_TRANSLATION_COLOR,
)


_PICKER_TRANSPARENT_COLOR = "#ff00ff"
_WDA_EXCLUDEFROMCAPTURE = 0x11
_ULW_ALPHA = 0x00000002
_DIB_RGB_COLORS = 0
_AC_SRC_OVER = 0
_AC_SRC_ALPHA = 1

_PAD_X = 6
_PAD_Y = 4
_BOX_GAP = 4
_BOX_RADIUS = 6
_BG_RGB = (22, 25, 37)
_OUTLINE_RGBA = (11, 13, 20, 255)
_STROKE_WIDTH = 2
_FADE_DURATION_MS = 700
_FADE_STEP_MS = 33
_MIN_FONT_SIZE = 8
_MIN_SELECTION_WIDTH = 16
_MIN_SELECTION_HEIGHT = 12
_UNSET = object()

_FONTS_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
_FONT_PATH = _FONTS_DIR / "segoeui.ttf"
_FALLBACK_FONT_CANDIDATES: tuple[Path, ...] = (
    _FONTS_DIR / "seguisym.ttf",
    _FONTS_DIR / "YuGothM.ttc",
    _FONTS_DIR / "YuGothR.ttc",
    _FONTS_DIR / "meiryo.ttc",
    _FONTS_DIR / "msgothic.ttc",
    _FONTS_DIR / "msyh.ttc",
    _FONTS_DIR / "malgun.ttf",
)
_INVISIBLE_RENDER_CHARS = dict.fromkeys((
    *range(0x200B, 0x2010),
    *range(0x202A, 0x202F),
    *range(0x2060, 0x2070),
    *range(0xFE00, 0xFE10),
    0xFEFF,
    *range(0xE0100, 0xE01F0),
))


def _strip_invisible_render_chars(text: str) -> str:
    return text.translate(_INVISIBLE_RENDER_CHARS)
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_FALLBACK_FACE_CACHE: dict[tuple[Path, int], ImageFont.FreeTypeFont | None] = {}


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


if sys.platform == "win32":
    _USER32 = ctypes.WinDLL("user32", use_last_error=True)
    _GDI32 = ctypes.WinDLL("gdi32", use_last_error=True)

    _USER32.SetWindowDisplayAffinity.argtypes = (wintypes.HWND, wintypes.DWORD)
    _USER32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    _USER32.GetWindowDisplayAffinity.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    _USER32.GetWindowDisplayAffinity.restype = wintypes.BOOL
    _USER32.GetDC.argtypes = (wintypes.HWND,)
    _USER32.GetDC.restype = wintypes.HDC
    _USER32.ReleaseDC.argtypes = (wintypes.HWND, wintypes.HDC)
    _USER32.ReleaseDC.restype = ctypes.c_int
    _USER32.UpdateLayeredWindow.argtypes = (
        wintypes.HWND,
        wintypes.HDC,
        ctypes.POINTER(wintypes.POINT),
        ctypes.POINTER(wintypes.SIZE),
        wintypes.HDC,
        ctypes.POINTER(wintypes.POINT),
        wintypes.COLORREF,
        ctypes.POINTER(_BLENDFUNCTION),
        wintypes.DWORD,
    )
    _USER32.UpdateLayeredWindow.restype = wintypes.BOOL

    _GDI32.CreateCompatibleDC.argtypes = (wintypes.HDC,)
    _GDI32.CreateCompatibleDC.restype = wintypes.HDC
    _GDI32.DeleteDC.argtypes = (wintypes.HDC,)
    _GDI32.DeleteDC.restype = wintypes.BOOL
    _GDI32.CreateDIBSection.argtypes = (
        wintypes.HDC,
        ctypes.POINTER(_BITMAPINFO),
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    )
    _GDI32.CreateDIBSection.restype = wintypes.HBITMAP
    _GDI32.SelectObject.argtypes = (wintypes.HDC, wintypes.HGDIOBJ)
    _GDI32.SelectObject.restype = wintypes.HGDIOBJ
    _GDI32.DeleteObject.argtypes = (wintypes.HGDIOBJ,)
    _GDI32.DeleteObject.restype = wintypes.BOOL
else:
    _USER32 = None
    _GDI32 = None


def primary_screen_region():
    """Return the primary display's bounds in the DPI-aware UI's screen pixels."""
    return 0, 0, GetSystemMetrics(0), GetSystemMetrics(1)


def virtual_screen_region():
    """Return the virtual multi-monitor desktop bounds in screen pixels."""
    x = GetSystemMetrics(win32con.SM_XVIRTUALSCREEN)
    y = GetSystemMetrics(win32con.SM_YVIRTUALSCREEN)
    width = GetSystemMetrics(win32con.SM_CXVIRTUALSCREEN)
    height = GetSystemMetrics(win32con.SM_CYVIRTUALSCREEN)
    if width <= 0 or height <= 0:
        return primary_screen_region()
    return x, y, width, height


def canvas_box(box, region, canvas_size):
    """Project a capture-relative box onto the canvas covering its capture region."""
    _, _, region_width, region_height = region
    canvas_width, canvas_height = canvas_size
    left, top, right, bottom = box
    scale_x = canvas_width / region_width
    scale_y = canvas_height / region_height
    return left * scale_x, top * scale_y, right * scale_x, bottom * scale_y


def set_capture_exclusion(window, enabled=True):
    if enabled and sys.getwindowsversion().build < 19041:
        raise RuntimeError("Capture exclusion requires Windows 10 version 2004 or newer.")

    hwnd = win32gui.GetAncestor(window.winfo_id(), win32con.GA_ROOT)
    affinity = wintypes.DWORD()
    requested = _WDA_EXCLUDEFROMCAPTURE if enabled else 0
    if not _USER32.SetWindowDisplayAffinity(hwnd, requested):
        raise ctypes.WinError(ctypes.get_last_error())
    if not _USER32.GetWindowDisplayAffinity(hwnd, ctypes.byref(affinity)):
        raise ctypes.WinError(ctypes.get_last_error())
    if affinity.value != requested:
        raise RuntimeError("Windows did not apply the requested capture exclusion.")


def _premultiply_bgra(image: Image.Image) -> np.ndarray:
    rgba_image = image if image.mode == "RGBA" else image.convert("RGBA")
    rgba = np.asarray(rgba_image, dtype=np.uint8)
    height, width = rgba.shape[:2]
    alpha = rgba[:, :, 3:4].astype(np.uint16)
    bgra = np.empty((height, width, 4), dtype=np.uint8)
    bgra[:, :, :3] = (rgba[:, :, 2::-1].astype(np.uint16) * alpha + 127) // 255
    bgra[:, :, 3] = rgba[:, :, 3]
    return bgra


def _premultiply_crop_bgra(image: Image.Image, dirty: tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = dirty
    crop = image.crop(dirty)
    return np.frombuffer(
        crop.convert("RGBa").tobytes("raw", "BGRa"), dtype=np.uint8,
    ).reshape((bottom - top, right - left, 4))


class _LayeredSurface:
    """Reusable GDI DIB surface backing a layered window across renders."""

    def __init__(self, width: int, height: int) -> None:
        self.size = (max(1, int(width)), max(1, int(height)))
        self.dirty_bbox: tuple[int, int, int, int] | None = None
        self.mem_dc = None
        self.hbmp = None
        self.old_bmp = None
        self.bits_ptr = None
        self.dib_view: np.ndarray | None = None
        if _USER32 is None or _GDI32 is None:
            return

        w, h = self.size
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # Top-down DIB matches row-major NumPy order.
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32

        screen_dc = _USER32.GetDC(0)
        if not screen_dc:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            mem_dc = _GDI32.CreateCompatibleDC(screen_dc)
            if not mem_dc:
                raise ctypes.WinError(ctypes.get_last_error())
            self.mem_dc = mem_dc
            bits = ctypes.c_void_p()
            hbmp = _GDI32.CreateDIBSection(
                screen_dc, ctypes.byref(bmi), _DIB_RGB_COLORS, ctypes.byref(bits), None, 0,
            )
            if not hbmp or not bits.value:
                if hbmp:
                    _GDI32.DeleteObject(hbmp)
                raise ctypes.WinError(ctypes.get_last_error())
            self.hbmp = hbmp
            self.bits_ptr = bits.value
            ctypes.memset(self.bits_ptr, 0, w * h * 4)
            self.old_bmp = _GDI32.SelectObject(self.mem_dc, self.hbmp)
            raw_buf = (ctypes.c_uint8 * (w * h * 4)).from_address(self.bits_ptr)
            self.dib_view = np.frombuffer(raw_buf, dtype=np.uint8).reshape((h, w, 4))
        except Exception:
            self.close()
            raise
        finally:
            _USER32.ReleaseDC(0, screen_dc)

    def clear_dirty(self) -> None:
        if self.dirty_bbox is not None and self.dib_view is not None:
            left, top, right, bottom = self.dirty_bbox
            self.dib_view[top:bottom, left:right] = 0
            self.dirty_bbox = None

    def update(self, hwnd: int, x: int, y: int, image: Image.Image | None) -> None:
        if _USER32 is None or self.mem_dc is None or self.dib_view is None:
            return
        self.clear_dirty()
        if image is not None:
            rgba_image = image if image.mode == "RGBA" else image.convert("RGBA")
            dirty = rgba_image.getbbox()
            if dirty is not None:
                left, top, right, bottom = dirty
                self.dib_view[top:bottom, left:right] = _premultiply_crop_bgra(rgba_image, dirty)
                self.dirty_bbox = dirty
        self._commit(hwnd, x, y)

    def update_tile(
        self,
        hwnd: int,
        x: int,
        y: int,
        tile: Image.Image | None,
        dirty: tuple[int, int, int, int] | None,
    ) -> None:
        if _USER32 is None or self.mem_dc is None or self.dib_view is None:
            return
        self.clear_dirty()
        if tile is not None and dirty is not None:
            left, top, right, bottom = dirty
            if right > left and bottom > top:
                rgba_tile = tile if tile.mode == "RGBA" else tile.convert("RGBA")
                self.dib_view[top:bottom, left:right] = np.frombuffer(
                    rgba_tile.convert("RGBa").tobytes("raw", "BGRa"), dtype=np.uint8,
                ).reshape((bottom - top, right - left, 4))
                self.dirty_bbox = dirty
        self._commit(hwnd, x, y)

    def _commit(self, hwnd: int, x: int, y: int) -> None:
        width, height = self.size
        pt_dst = wintypes.POINT(int(x), int(y))
        pt_src = wintypes.POINT(0, 0)
        size = wintypes.SIZE(width, height)
        blend = _BLENDFUNCTION(_AC_SRC_OVER, 0, 255, _AC_SRC_ALPHA)
        if not _USER32.UpdateLayeredWindow(
            hwnd, 0, ctypes.byref(pt_dst), ctypes.byref(size), self.mem_dc, ctypes.byref(pt_src),
            0, ctypes.byref(blend), _ULW_ALPHA,
        ):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        self.dib_view = None
        self.bits_ptr = None
        self.dirty_bbox = None
        if _GDI32 is None:
            self.old_bmp = None
            self.hbmp = None
            self.mem_dc = None
            return
        if self.old_bmp and self.mem_dc:
            _GDI32.SelectObject(self.mem_dc, self.old_bmp)
        self.old_bmp = None
        if self.hbmp:
            _GDI32.DeleteObject(self.hbmp)
            self.hbmp = None
        if self.mem_dc:
            _GDI32.DeleteDC(self.mem_dc)
            self.mem_dc = None


def _move_layered(hwnd: int, x: int, y: int) -> None:
    if _USER32 is None:
        return
    pt_dst = wintypes.POINT(int(x), int(y))
    if not _USER32.UpdateLayeredWindow(hwnd, 0, ctypes.byref(pt_dst), None, 0, None, 0, None, 0):
        win32gui.SetWindowPos(
            hwnd, 0, int(x), int(y), 0, 0,
            win32con.SWP_NOSIZE | win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE,
        )


@functools.lru_cache(maxsize=64)
def _read_font_codepoints(path: Path, face_index: int = 0) -> frozenset[int]:
    """Read supported Unicode codepoints from a TTF/OTF or TTC font's cmap table."""
    if face_index < 0:
        return frozenset()
    try:
        with open(path, "rb") as fh:
            tag = fh.read(4)
            if tag == b"ttcf":
                header = fh.read(8)
                if len(header) < 8:
                    return frozenset()
                _major, _minor, num_fonts = struct.unpack(">HHI", header)
                if face_index >= num_fonts:
                    return frozenset()
                fh.seek(12 + 4 * face_index)
                offset_raw = fh.read(4)
                if len(offset_raw) < 4:
                    return frozenset()
                offset_table_pos = struct.unpack(">I", offset_raw)[0]
                fh.seek(offset_table_pos)
                sfnt_hdr = fh.read(12)
                if len(sfnt_hdr) < 12:
                    return frozenset()
                sfnt_tag, num_tables = struct.unpack_from(">4sH", sfnt_hdr, 0)
                if sfnt_tag not in (b"\x00\x01\x00\x00", b"OTTO"):
                    return frozenset()
            elif tag in (b"\x00\x01\x00\x00", b"OTTO"):
                if face_index != 0:
                    return frozenset()
                rest = fh.read(8)
                if len(rest) < 8:
                    return frozenset()
                num_tables = struct.unpack_from(">H", rest, 0)[0]
            else:
                return frozenset()

            cmap_offset = 0
            cmap_length = 0
            table_dir = fh.read(num_tables * 16)
            actual_tables = len(table_dir) // 16
            for idx in range(actual_tables):
                rec_tag, _checksum, rec_offset, rec_length = struct.unpack_from(">4sIII", table_dir, idx * 16)
                if rec_tag == b"cmap":
                    cmap_offset = rec_offset
                    cmap_length = rec_length
                    break
            if cmap_length < 4:
                return frozenset()
            fh.seek(cmap_offset)
            cmap_data = fh.read(cmap_length)
    except (OSError, struct.error, ValueError):
        return frozenset()

    if len(cmap_data) < 4:
        return frozenset()
    try:
        _version, num_subtables = struct.unpack_from(">HH", cmap_data, 0)
        best: tuple[int, int, int] | None = None
        for idx in range(num_subtables):
            rec_pos = 4 + idx * 8
            if rec_pos + 8 > len(cmap_data):
                break
            platform_id, encoding_id, subtable_offset = struct.unpack_from(">HHI", cmap_data, rec_pos)
            if subtable_offset + 2 > len(cmap_data):
                continue
            fmt = struct.unpack_from(">H", cmap_data, subtable_offset)[0]
            priority: int | None = None
            if fmt == 12 and (platform_id, encoding_id) == (3, 10):
                priority = 0
            elif fmt == 12 and (platform_id, encoding_id) == (0, 4):
                priority = 1
            elif fmt == 4 and (platform_id, encoding_id) == (3, 1):
                priority = 2
            elif fmt == 4 and (platform_id, encoding_id) == (0, 3):
                priority = 3
            if priority is not None and (best is None or priority < best[0]):
                best = (priority, fmt, subtable_offset)
        if best is None:
            return frozenset()

        _priority, fmt, subtable_offset = best
        codepoints: set[int] = set()
        if fmt == 12:
            if subtable_offset + 16 > len(cmap_data):
                return frozenset()
            _f, _reserved, _length, _lang, num_groups = struct.unpack_from(">HHIII", cmap_data, subtable_offset)
            max_groups = (len(cmap_data) - (subtable_offset + 16)) // 12
            pos = subtable_offset + 16
            for _ in range(min(num_groups, max_groups)):
                start_code, end_code, start_glyph = struct.unpack_from(">III", cmap_data, pos)
                pos += 12
                if start_code > end_code:
                    continue
                end_code = min(end_code, 0x10FFFF)
                first_code = start_code + (1 if start_glyph == 0 else 0)
                if first_code <= end_code:
                    codepoints.update(range(first_code, end_code + 1))
        else:
            if subtable_offset + 14 > len(cmap_data):
                return frozenset()
            _f, _length, _lang, seg_count_x2, _sr, _es, _rs = struct.unpack_from(">HHHHHHH", cmap_data, subtable_offset)
            if seg_count_x2 == 0 or seg_count_x2 % 2 != 0:
                return frozenset()
            seg_count = seg_count_x2 // 2
            end_off = subtable_offset + 14
            start_off = end_off + seg_count_x2 + 2
            delta_off = start_off + seg_count_x2
            range_off = delta_off + seg_count_x2
            if range_off + seg_count_x2 > len(cmap_data):
                return frozenset()
            end_codes = struct.unpack_from(f">{seg_count}H", cmap_data, end_off)
            start_codes = struct.unpack_from(f">{seg_count}H", cmap_data, start_off)
            id_deltas = struct.unpack_from(f">{seg_count}h", cmap_data, delta_off)
            id_range_offsets = struct.unpack_from(f">{seg_count}H", cmap_data, range_off)
            for idx in range(seg_count):
                start = start_codes[idx]
                end = end_codes[idx]
                if start == 0xFFFF and end == 0xFFFF:
                    break
                if start > end:
                    continue
                delta = id_deltas[idx]
                range_offset = id_range_offsets[idx]
                if range_offset == 0:
                    zero_cp = (-delta) & 0xFFFF
                    if start <= zero_cp <= end:
                        if start < zero_cp:
                            codepoints.update(range(start, zero_cp))
                        if zero_cp < end:
                            codepoints.update(range(zero_cp + 1, end + 1))
                    else:
                        codepoints.update(range(start, end + 1))
                else:
                    entry_pos = range_off + 2 * idx
                    for cp in range(start, end + 1):
                        glyph_pos = entry_pos + range_offset + 2 * (cp - start)
                        if glyph_pos + 2 > len(cmap_data):
                            break
                        glyph_index = struct.unpack_from(">H", cmap_data, glyph_pos)[0]
                        if glyph_index != 0 and ((glyph_index + delta) & 0xFFFF) != 0:
                            codepoints.add(cp)
    except (struct.error, ValueError):
        return frozenset()

    return frozenset(codepoints)


@functools.lru_cache(maxsize=4)
def _available_fallback_specs(candidates: tuple[Path, ...]) -> tuple[tuple[Path, frozenset[int]], ...]:
    specs: list[tuple[Path, frozenset[int]]] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        codepoints = _read_font_codepoints(candidate)
        if codepoints:
            specs.append((candidate, codepoints))
    return tuple(specs)


def _primary_codepoints() -> frozenset[int]:
    return _read_font_codepoints(_FONT_PATH)


def _get_font(size: int):
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    font = None
    for candidate in (_FONT_PATH, "segoeui.ttf"):
        try:
            font = ImageFont.truetype(str(candidate), size)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(size=size)
    _FONT_CACHE[size] = font
    return font


def _get_fallback_catalog() -> tuple[tuple[Path, frozenset[int]], ...]:
    return _available_fallback_specs(tuple(_FALLBACK_FONT_CANDIDATES))


def _get_fallback_face(path: Path, size: int) -> ImageFont.FreeTypeFont | None:
    cache_key = (path, size)
    if cache_key in _FALLBACK_FACE_CACHE:
        return _FALLBACK_FACE_CACHE[cache_key]
    try:
        font: ImageFont.FreeTypeFont | None = ImageFont.truetype(str(path), size)
    except OSError:
        font = None
    _FALLBACK_FACE_CACHE[cache_key] = font
    return font


def _split_font_runs(line: str, size: int) -> list[tuple[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]]:
    line = line.translate(_INVISIBLE_RENDER_CHARS)
    primary_font = _get_font(size)
    if not line:
        return [(line, primary_font)]
    primary_cps = _primary_codepoints()
    if not primary_cps or all(ord(ch) in primary_cps for ch in line):
        return [(line, primary_font)]
    catalog = _get_fallback_catalog()
    if not catalog:
        return [(line, primary_font)]
    runs: list[tuple[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]] = []
    current_font = None
    current_chars: list[str] = []
    for ch in line:
        cp = ord(ch)
        if cp in primary_cps:
            chosen_font = primary_font
        else:
            chosen_font = primary_font
            for fb_path, fb_cps in catalog:
                if cp in fb_cps:
                    fb_font = _get_fallback_face(fb_path, size)
                    if fb_font is not None:
                        chosen_font = fb_font
                        break
        if chosen_font is current_font:
            current_chars.append(ch)
        else:
            if current_chars:
                runs.append(("".join(current_chars), current_font))
            current_font = chosen_font
            current_chars = [ch]
    if current_chars:
        runs.append(("".join(current_chars), current_font))
    return runs


def _font_metrics(font) -> tuple[int, int]:
    if hasattr(font, "getmetrics"):
        ascent, descent = font.getmetrics()
        return int(ascent), int(descent)
    bbox = font.getbbox("Ag") if hasattr(font, "getbbox") else (0, 0, 8, 12)
    return max(1, int(bbox[3])), 0


def _single_font_bbox(draw: ImageDraw.ImageDraw, text: str, font, stroke_width: int) -> tuple[int, int, int, int]:
    if hasattr(font, "getbbox"):
        return font.getbbox(text, stroke_width=stroke_width)
    return draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)


def _run_advance(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    if not text:
        return 0.0
    if hasattr(font, "getlength"):
        return float(font.getlength(text))
    bbox = _single_font_bbox(draw, text, font, 0)
    return float(bbox[2] - bbox[0])


class _LineLayout(NamedTuple):
    runs: list[tuple[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]]
    width: int
    left_offset: int
    top_offset: int
    bottom_offset: int
    max_ascent: int
    max_descent: int


class _MultilineLayout(NamedTuple):
    size: int
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    use_single_primary: bool
    text_bbox: tuple[int, int, int, int]
    text_w: int
    text_h: int
    lines: tuple[_LineLayout, ...]
    line_y_offsets: tuple[int, ...]


_SCRATCH_IMAGE = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
_SCRATCH_DRAW = ImageDraw.Draw(_SCRATCH_IMAGE)


@functools.lru_cache(maxsize=4096)
def _layout_line_runs_cached(line: str, size: int, stroke_width: int) -> _LineLayout:
    return _layout_line_runs_uncached(_SCRATCH_DRAW, line, size, stroke_width)


def _layout_line_runs(draw: ImageDraw.ImageDraw, line: str, size: int, stroke_width: int) -> _LineLayout:
    cleaned = line.translate(_INVISIBLE_RENDER_CHARS)
    if _get_font is _DEFAULT_GET_FONT and _split_font_runs is _DEFAULT_SPLIT_FONT_RUNS:
        return _layout_line_runs_cached(cleaned, size, stroke_width)
    return _layout_line_runs_uncached(draw, cleaned, size, stroke_width)


def _layout_line_runs_uncached(draw: ImageDraw.ImageDraw, line: str, size: int, stroke_width: int) -> _LineLayout:
    line = line.translate(_INVISIBLE_RENDER_CHARS)
    primary_font = _get_font(size)
    runs = _split_font_runs(line, size)
    if not line:
        ascent, descent = _font_metrics(primary_font)
        return _LineLayout(runs, 0, 0, 0, ascent + descent, ascent, descent)
    if len(runs) == 1:
        seg, run_font = runs[0]
        bbox = _single_font_bbox(draw, seg, run_font, stroke_width)
        ascent, descent = _font_metrics(run_font)
        width = max(0, int(math.ceil(bbox[2] - bbox[0])))
        return _LineLayout(runs, width, int(bbox[0]), int(bbox[1]), int(bbox[3]), ascent, descent)

    metrics = [_font_metrics(run_font) for _, run_font in runs]
    max_ascent = max(ascent for ascent, _ in metrics)
    max_descent = max(descent for _, descent in metrics)
    cur_x = 0.0
    min_left: float | None = None
    max_right: float | None = None
    min_top: int | None = None
    max_bottom: int | None = None
    for (seg, run_font), (run_ascent, _run_descent) in zip(runs, metrics):
        if not seg:
            continue
        y_off = max_ascent - run_ascent
        bbox = _single_font_bbox(draw, seg, run_font, stroke_width)
        r_left = cur_x + bbox[0]
        r_right = cur_x + bbox[2]
        r_top = y_off + bbox[1]
        r_bottom = y_off + bbox[3]
        min_left = r_left if min_left is None else min(min_left, r_left)
        max_right = r_right if max_right is None else max(max_right, r_right)
        min_top = r_top if min_top is None else min(min_top, r_top)
        max_bottom = r_bottom if max_bottom is None else max(max_bottom, r_bottom)
        cur_x += _run_advance(draw, seg, run_font)

    left_offset = 0 if min_left is None else math.floor(min_left)
    advance_width = math.ceil(cur_x) + 2 * stroke_width
    bbox_width = 0 if min_left is None or max_right is None else max(0, math.ceil(max_right - left_offset))
    width = max(advance_width, bbox_width)
    top_offset = 0 if min_top is None else int(min_top)
    bottom_offset = (max_ascent + max_descent) if max_bottom is None else int(max_bottom)
    return _LineLayout(runs, width, left_offset, top_offset, bottom_offset, max_ascent, max_descent)


def _measure_line(draw: ImageDraw.ImageDraw, line: str, size: int, stroke_width: int) -> tuple[int, int, int]:
    layout = _layout_line_runs(draw, line, size, stroke_width)
    return layout.width, layout.top_offset, layout.bottom_offset


def _measure_multiline(
    draw: ImageDraw.ImageDraw,
    wrapped: str,
    size: int,
    spacing: int,
    stroke_width: int,
) -> _MultilineLayout:
    wrapped = wrapped.translate(_INVISIBLE_RENDER_CHARS)
    primary_font = _get_font(size)
    raw_lines = wrapped.split("\n")
    line_layouts = tuple(_layout_line_runs(draw, ln, size, stroke_width) for ln in raw_lines)
    use_single_primary = all(
        len(layout.runs) == 1 and layout.runs[0][1] is primary_font
        for layout in line_layouts
    )
    if use_single_primary:
        text_bbox = draw.multiline_textbbox(
            (0, 0), wrapped, font=primary_font, spacing=spacing, stroke_width=stroke_width,
        )
        return _MultilineLayout(
            size=size,
            font=primary_font,
            use_single_primary=True,
            text_bbox=text_bbox,
            text_w=text_bbox[2] - text_bbox[0],
            text_h=text_bbox[3] - text_bbox[1],
            lines=line_layouts,
            line_y_offsets=(),
        )

    y_offsets: list[int] = []
    cursor_y = 0
    max_w = 0
    total_h = 0
    last_idx = len(line_layouts) - 1
    for idx, layout in enumerate(line_layouts):
        y_offsets.append(cursor_y)
        if layout.width > max_w:
            max_w = layout.width
        ink_h = max(1, layout.bottom_offset - layout.top_offset)
        total_h = max(total_h, cursor_y + ink_h)
        if idx < last_idx:
            step = max(ink_h, layout.max_ascent + layout.max_descent)
            cursor_y += step + spacing
    return _MultilineLayout(
        size=size,
        font=primary_font,
        use_single_primary=False,
        text_bbox=(0, 0, max_w, total_h),
        text_w=max_w,
        text_h=total_h,
        lines=line_layouts,
        line_y_offsets=tuple(y_offsets),
    )


def _draw_multiline(
    draw: ImageDraw.ImageDraw,
    wrapped: str,
    layout: _MultilineLayout,
    ink_x: int,
    ink_y: int,
    *,
    text_rgba: tuple[int, int, int, int],
    spacing: int,
    stroke_width: int,
    stroke_fill,
) -> None:
    if layout.use_single_primary:
        wrapped = wrapped.translate(_INVISIBLE_RENDER_CHARS)
        draw_kwargs = {
            "font": layout.font,
            "fill": text_rgba,
            "spacing": spacing,
            "stroke_width": stroke_width,
        }
        if stroke_width > 0 and stroke_fill is not None:
            draw_kwargs["stroke_fill"] = stroke_fill
        draw.multiline_text(
            (ink_x - layout.text_bbox[0], ink_y - layout.text_bbox[1]),
            wrapped,
            **draw_kwargs,
        )
        return

    for line_layout, y_offset in zip(layout.lines, layout.line_y_offsets):
        if not any(seg for seg, _ in line_layout.runs):
            continue
        line_baseline_y = ink_y + y_offset - line_layout.top_offset + line_layout.max_ascent
        cur_x = float(ink_x - line_layout.left_offset)
        for seg, run_font in line_layout.runs:
            if not seg:
                continue
            run_ascent, _ = _font_metrics(run_font)
            run_kwargs = {
                "font": run_font,
                "fill": text_rgba,
                "stroke_width": stroke_width,
            }
            if stroke_width > 0 and stroke_fill is not None:
                run_kwargs["stroke_fill"] = stroke_fill
            draw.text((cur_x, line_baseline_y - run_ascent), seg, **run_kwargs)
            cur_x += _run_advance(draw, seg, run_font)


def _parse_hex_rgb(color: str) -> tuple[int, int, int]:
    cleaned = color.lstrip("#")
    return int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font, stroke_width: int, *, size: int | None = None) -> int:
    if not text:
        return 0
    if size is not None:
        return _measure_line(draw, text, size, stroke_width)[0]
    if hasattr(font, "getbbox"):
        bbox = font.getbbox(text, stroke_width=stroke_width)
        return bbox[2] - bbox[0]
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return bbox[2] - bbox[0]


def _wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font, max_width: int, stroke_width: int, *, size: int | None = None,
) -> str:
    text = text.translate(_INVISIBLE_RENDER_CHARS)
    wrapped_lines = []
    for paragraph in text.splitlines() or [""]:
        words = paragraph.split()
        if not words:
            wrapped_lines.append("")
            continue
        joined = " ".join(words)
        if _text_width(draw, joined, font, stroke_width, size=size) <= max_width:
            wrapped_lines.append(joined)
            continue
        current = ""
        for word in words:
            candidate = f"{current} {word}" if current else word
            if _text_width(draw, candidate, font, stroke_width, size=size) <= max_width:
                current = candidate
                continue
            if current:
                wrapped_lines.append(current)
                current = ""
            if _text_width(draw, word, font, stroke_width, size=size) <= max_width:
                current = word
                continue
            chunk = ""
            for ch in word:
                next_chunk = chunk + ch
                if chunk and _text_width(draw, next_chunk, font, stroke_width, size=size) > max_width:
                    wrapped_lines.append(chunk)
                    chunk = ch
                else:
                    chunk = next_chunk
            current = chunk
        if current:
            wrapped_lines.append(current)
    return "\n".join(wrapped_lines)


def _overlapping_min_top(
    placed_boxes: list[tuple[int, int, int, int]] | tuple[tuple[int, int, int, int], ...] | None,
    left: int,
    right: int,
    base_min_top: int,
) -> int:
    min_top = base_min_top
    if not placed_boxes:
        return min_top
    for px1, _py1, px2, py2 in placed_boxes:
        if px1 < right + _BOX_GAP and px2 > left - _BOX_GAP:
            candidate = py2 + _BOX_GAP
            if candidate > min_top:
                min_top = candidate
    return min_top


HOOK_FALLBACK_POLICY = "hook_fallback"


def hook_fallback_boxes(width, height, anchors):
    """Pack unlocated Text Hook items in the lower half, clear of located text."""
    count = anchors.count(None)
    if not count or width <= 0 or height <= 0:
        return []
    gap, min_row = 8, 28
    top, bottom = height // 2, height * 9 // 10
    free = []
    cursor = top
    for start, end in sorted((box[1] - gap, box[3] + gap) for box in anchors if box is not None):
        if end <= cursor:
            continue
        if start >= bottom:
            break
        if start > cursor:
            free.append((cursor, start))
        cursor = end
    if cursor < bottom:
        free.append((cursor, bottom))

    def capacity(row):
        return sum((end - start + gap) // (row + gap) for start, end in free)

    # Keep the normal subtitle height when space allows, then compress rows.
    preferred = max(min_row, bottom - height * 4 // 5)
    low, high = min_row, preferred
    row = min_row
    while low <= high:
        mid = (low + high) // 2
        if capacity(mid) >= count:
            row = mid
            low = mid + 1
        else:
            high = mid - 1

    margin = width // 16
    boxes = []
    for start, end in reversed(free):
        while end - row >= start and len(boxes) < count:
            boxes.append((margin, end - row, width - margin, end))
            end -= row + gap
    return boxes


_VALID_BOX_POLICIES = frozenset({"cover_box", "fit_text", "compact_bottom"})


def _normalize_box_policy(box_policy: object, *, compact_background: bool = False) -> str:
    if box_policy == HOOK_FALLBACK_POLICY:
        return HOOK_FALLBACK_POLICY
    if compact_background:
        return "compact_bottom"
    return box_policy if box_policy in _VALID_BOX_POLICIES else "cover_box"


def _resolve_box_policy(line) -> str:
    return _normalize_box_policy(
        getattr(line, "box_policy", "cover_box"),
        compact_background=bool(getattr(line, "compact_background", False)),
    )


_DEFAULT_GET_FONT = _get_font
_DEFAULT_SPLIT_FONT_RUNS = _split_font_runs


class LiveOverlay:
    """Single per-pixel alpha layered overlay rendered via Pillow and UpdateLayeredWindow."""

    def __init__(self, parent):
        self.window = tk.Toplevel(parent)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        self.region = None
        self._last_frame_cache: Image.Image | None = None
        self._last_tile: tuple[tuple[int, int], Image.Image, tuple[int, int, int, int]] | None = None
        self.rendered_boxes = ()
        self._translation_color = DEFAULT_TRANSLATION_COLOR
        self._font_scale = DEFAULT_OVERLAY_FONT_SCALE
        self._bg_opacity = DEFAULT_OVERLAY_BG_OPACITY
        self._text_outline = DEFAULT_OVERLAY_TEXT_OUTLINE
        self._idle_timeout_ms = DEFAULT_OVERLAY_IDLE_TIMEOUT_MS
        self._idle_fade_job = None
        self._fade_started = None
        self._fade_alpha = 1.0
        self._rendered_lines = ()
        self._render_key = None
        self._rendered_pos = None
        self._prepared = False
        self._surface: _LayeredSurface | None = None
        self._edit_speaker = None
        self._edit_buttons = []
        self._edit_label = ""
        self._exclude_edit_buttons = False

    @property
    def last_frame(self) -> Image.Image | None:
        if self._last_frame_cache is not None:
            return self._last_frame_cache
        if self._last_tile is None:
            return None
        size, tile, (left, top, _right, _bottom) = self._last_tile
        full = Image.new("RGBA", size, (0, 0, 0, 0))
        full.paste(tile, (left, top))
        self._last_frame_cache = full
        return full

    @last_frame.setter
    def last_frame(self, value: Image.Image | None) -> None:
        self._last_frame_cache = value
        self._last_tile = None

    def _close_surface(self) -> None:
        if self._surface is not None:
            self._surface.close()
            self._surface = None

    def _ensure_surface(self, width: int, height: int) -> _LayeredSurface | None:
        size = (max(1, int(width)), max(1, int(height)))
        if self._surface is not None and self._surface.size == size:
            return self._surface
        self._close_surface()
        self._surface = _LayeredSurface(*size)
        return self._surface

    def _blit_layered(self, hwnd: int, x: int, y: int, image: Image.Image) -> None:
        width, height = image.size
        surface = self._ensure_surface(width, height)
        if surface is not None:
            surface.update(hwnd, x, y, image)

    def _blit_layered_tile(
        self,
        hwnd: int,
        x: int,
        y: int,
        size: tuple[int, int],
        tile: Image.Image,
        dirty: tuple[int, int, int, int],
    ) -> None:
        surface = self._ensure_surface(size[0], size[1])
        if surface is not None:
            surface.update_tile(hwnd, x, y, tile, dirty)

    def _blit_empty(self, hwnd: int, x: int, y: int, width: int, height: int) -> None:
        surface = self._ensure_surface(width, height)
        if surface is not None:
            surface.update(hwnd, x, y, None)

    def _hwnd(self) -> int:
        return win32gui.GetAncestor(self.window.winfo_id(), win32con.GA_ROOT)

    def _ensure_layered_style(self) -> int:
        self.window.update_idletasks()
        hwnd = self._hwnd()
        styles = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        required = win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_NOACTIVATE
        if (styles & required) != required:
            win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE, styles | required)
        return hwnd

    def _cancel_idle_fade(self):
        if self._idle_fade_job is not None:
            try:
                self.window.after_cancel(self._idle_fade_job)
            except tk.TclError:
                pass
            self._idle_fade_job = None
        self._fade_started = None

    def _arm_idle_fade(self):
        self._cancel_idle_fade()
        if self._idle_timeout_ms <= 0 or self.region is None or not self._rendered_lines:
            return
        self._idle_fade_job = self.window.after(self._idle_timeout_ms, self._start_idle_fade)

    def _note_dialogue_activity(self, *, restore=False):
        restore_opacity = restore and self._fade_alpha < 1.0
        self._fade_alpha = 1.0
        self._arm_idle_fade()
        if restore_opacity:
            self._blit_current_tile()

    def _restore_idle_opacity(self):
        if self._fade_alpha >= 1.0:
            self._fade_alpha = 1.0
            return
        self._fade_alpha = 1.0
        self._blit_current_tile()

    def _fade_tile_image(self, tile: Image.Image) -> Image.Image:
        if self._fade_alpha >= 0.999:
            return tile
        faded = tile.copy()
        alpha = faded.getchannel("A").point(lambda value: round(value * self._fade_alpha))
        faded.putalpha(alpha)
        return faded

    def _blit_current_tile(self):
        self._sync_edit_button_opacity()
        if self.region is None or self._last_tile is None or self.window.state() == "withdrawn":
            return
        size, tile, dirty = self._last_tile
        hwnd = self._ensure_layered_style()
        self._blit_layered_tile(hwnd, self.region[0], self.region[1], size, self._fade_tile_image(tile), dirty)

    def _sync_edit_button_opacity(self):
        overlay_visible = self.window.state() != "withdrawn" and self._fade_alpha > 0.001
        for window, _button, position in self._edit_buttons:
            if position is None:
                continue
            if not overlay_visible:
                if window.state() != "withdrawn":
                    window.withdraw()
                continue
            try:
                window.attributes("-alpha", max(0.05, min(1.0, self._fade_alpha)))
            except tk.TclError:
                pass
            if window.state() == "withdrawn":
                window.deiconify()
            self._position_edit_button(window, position)

    def _start_idle_fade(self):
        self._idle_fade_job = None
        if self._idle_timeout_ms <= 0 or self.region is None or not self._rendered_lines or self._last_tile is None:
            return
        self._fade_started = monotonic()
        self._step_idle_fade()

    def _step_idle_fade(self):
        self._idle_fade_job = None
        if (
            self._fade_started is None or self.region is None
            or not self._rendered_lines or self._last_tile is None
        ):
            return
        progress = min(1.0, (monotonic() - self._fade_started) * 1000 / _FADE_DURATION_MS)
        self._fade_alpha = max(0.0, 1.0 - progress)
        self._blit_current_tile()
        if progress < 1.0:
            self._idle_fade_job = self.window.after(_FADE_STEP_MS, self._step_idle_fade)
        else:
            self._fade_started = None

    def set_idle_timeout(self, timeout_ms):
        new_timeout = max(0, int(timeout_ms))
        if new_timeout == self._idle_timeout_ms:
            return
        self._idle_timeout_ms = new_timeout
        self._cancel_idle_fade()
        self._restore_idle_opacity()
        self._arm_idle_fade()

    def set_speaker_editor(self, callback, label):
        self._edit_speaker = callback
        self._edit_label = label

    def set_appearance(self, *, color=_UNSET, font_scale=_UNSET, bg_opacity=_UNSET, text_outline=_UNSET):
        changed = False
        if color is not _UNSET:
            normalized = (color or DEFAULT_TRANSLATION_COLOR).lower()
            if normalized != self._translation_color:
                self._translation_color = normalized
                changed = True
        if font_scale is not _UNSET:
            new_scale = int(font_scale)
            if new_scale != self._font_scale:
                self._font_scale = new_scale
                changed = True
        if bg_opacity is not _UNSET:
            new_opacity = int(bg_opacity)
            if new_opacity != self._bg_opacity:
                self._bg_opacity = new_opacity
                changed = True
        if text_outline is not _UNSET:
            new_outline = bool(text_outline)
            if new_outline != self._text_outline:
                self._text_outline = new_outline
                changed = True
        if not changed:
            return
        self._render_key = None
        if self.region is not None and self._rendered_lines:
            self.render(self.region, self._rendered_lines, activity=False)

    def set_translation_color(self, color):
        self.set_appearance(color=color)

    def prepare(self, region, *, exclude_from_capture=True):
        self._cancel_idle_fade()
        self._fade_alpha = 1.0
        if exclude_from_capture != self._exclude_edit_buttons:
            for window, _button, _position in self._edit_buttons:
                window.destroy()
            self._edit_buttons.clear()
        self._exclude_edit_buttons = bool(exclude_from_capture)
        self._rendered_lines = ()
        self._render_key = None
        self._rendered_pos = None
        self.last_frame = None
        self.rendered_boxes = ()
        self._hide_edit_buttons()

        x, y, width, height = region
        width = max(1, int(width))
        height = max(1, int(height))
        was_withdrawn = self.window.state() == "withdrawn"
        try:
            hwnd = self._ensure_layered_style()
            self.set_capture_exclusion(exclude_from_capture)
            self._blit_empty(hwnd, x, y, width, height)
            if was_withdrawn or not self._prepared:
                self.window.deiconify()
                win32gui.SetWindowPos(
                    hwnd, win32con.HWND_TOPMOST, x, y, 0, 0,
                    win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE,
                )
        except (OSError, RuntimeError, win32gui.error):
            self.hide()
            raise
        self.region = region
        self._prepared = True

    def set_capture_exclusion(self, enabled):
        self._exclude_edit_buttons = bool(enabled)
        set_capture_exclusion(self.window, enabled)
        for window, _button, _position in self._edit_buttons:
            if window.winfo_exists():
                set_capture_exclusion(window, enabled)

    def move(self, region):
        previous = self.region
        self.region = region
        x, y, width, height = region
        width = max(1, int(width))
        height = max(1, int(height))
        size_changed = previous is None or previous[2:] != region[2:]
        if size_changed:
            self._render_key = None
            if self._last_tile is not None and self._last_tile[0] != (width, height):
                self.last_frame = None
            elif self._last_frame_cache is not None and self._last_frame_cache.size != (width, height):
                self.last_frame = None
        if self.window.state() != "withdrawn":
            hwnd = self._ensure_layered_style()
            if not size_changed:
                _move_layered(hwnd, x, y)
                self._rendered_pos = (x, y)
            elif self._rendered_lines:
                self.render(region, self._rendered_lines, activity=False)
                return
            else:
                self._blit_empty(hwnd, x, y, width, height)
                self._rendered_pos = (x, y)
        for window, _button, position in self._edit_buttons:
            if position is not None:
                self._position_edit_button(window, position)

    def set_visible(self, visible):
        if visible and self.window.state() == "withdrawn":
            self.window.deiconify()
            if self.region is not None:
                hwnd = self._ensure_layered_style()
                x, y, width, height = self.region
                if self._render_key is None and self._rendered_lines:
                    self.render(self.region, self._rendered_lines, activity=False)
                elif self._last_tile is not None and self._last_tile[0] == (max(1, int(width)), max(1, int(height))):
                    t_size, t_img, t_dirty = self._last_tile
                    self._blit_layered_tile(hwnd, x, y, t_size, self._fade_tile_image(t_img), t_dirty)
                    self._rendered_pos = (x, y)
                elif self._last_frame_cache is not None and self._last_frame_cache.size == (max(1, int(width)), max(1, int(height))):
                    self._blit_layered(hwnd, x, y, self._fade_tile_image(self._last_frame_cache))
                    self._rendered_pos = (x, y)
                else:
                    self._blit_empty(hwnd, x, y, max(1, width), max(1, height))
                    self._rendered_pos = (x, y)
                win32gui.SetWindowPos(
                    hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
                    win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE,
                )
        elif not visible and self.window.state() != "withdrawn":
            self.window.withdraw()
        for window, _button, position in self._edit_buttons:
            if visible and position is not None:
                if window.state() == "withdrawn":
                    window.deiconify()
                self._position_edit_button(window, position)
            elif window.state() != "withdrawn":
                window.withdraw()
        self._sync_edit_button_opacity()

    def render(self, region, lines, *, activity=True):
        if region != self.region:
            return
        line_key = tuple(
            (
                tuple(line.box),
                line.translation,
                bool(getattr(line, "compact_background", False)),
                getattr(line, "cover_source", False),
                _resolve_box_policy(line),
                getattr(line, "role", ""),
                getattr(line, "source", ""),
            )
            for line in lines
        )
        render_key = (
            region[2:],
            line_key,
            self._translation_color,
            self._font_scale,
            self._bg_opacity,
            self._text_outline,
            self._edit_speaker is not None,
            self._edit_label,
        )
        active_lines = [line for line in lines if line.translation.translate(_INVISIBLE_RENDER_CHARS).strip()]
        if render_key == self._render_key:
            if activity and active_lines:
                self._note_dialogue_activity(restore=True)
            if self.window.state() != "withdrawn" and self._rendered_pos != region[:2]:
                _move_layered(self._ensure_layered_style(), region[0], region[1])
                self._rendered_pos = region[:2]
            return

        if not active_lines:
            self._cancel_idle_fade()
            self._fade_alpha = 1.0
            self._rendered_lines = ()
            self.last_frame = None
            self.rendered_boxes = ()
            self._render_key = render_key
            self._hide_edit_buttons()
            if self.window.state() != "withdrawn":
                hwnd = self._ensure_layered_style()
                self._blit_empty(hwnd, region[0], region[1], max(1, region[2]), max(1, region[3]))
                self._rendered_pos = region[:2]
            return

        canvas_width = max(1, int(region[2]))
        canvas_height = max(1, int(region[3]))
        size = (canvas_width, canvas_height)
        text_rgba = (*_parse_hex_rgb(self._translation_color), 255)
        stroke_width = _STROKE_WIDTH if self._text_outline else 0
        stroke_fill = _OUTLINE_RGBA if self._text_outline else None

        projected = sorted(
            (
                (canvas_box(line.box, region, size), index, line)
                for index, line in enumerate(active_lines)
            ),
            key=lambda item: (_resolve_box_policy(item[2]) == HOOK_FALLBACK_POLICY, item[0][1], item[0][0], item[1]),
        )

        placed_boxes: list[tuple[int, int, int, int]] = []
        plans = []
        edit_count = 0
        for box, _order, line in projected:
            compact = bool(getattr(line, "compact_background", False))
            box_policy = _resolve_box_policy(line)
            if box_policy == HOOK_FALLBACK_POLICY and any(
                box[0] < placed[2] and placed[0] < box[2]
                and box[1] < placed[3] and placed[1] < box[3]
                for placed in placed_boxes
            ):
                continue
            plan = self._plan_label(
                _SCRATCH_DRAW, line.translation, box, size,
                placed_boxes=placed_boxes,
                stroke_width=stroke_width,
                compact_background=compact,
                cover_source=getattr(line, "cover_source", False),
                box_policy=box_policy,
            )
            tile_box = plan[0]
            plans.append(plan)
            placed_boxes.append(tile_box)
            if self._edit_speaker is not None and getattr(line, "role", "") == "speaker":
                if self._draw_edit_button(edit_count, line, tile_box, size):
                    edit_count += 1

        if not plans:
            self.clear()
            return

        pad = max(stroke_width + 6, 8)
        dirty_left = canvas_width
        dirty_top = canvas_height
        dirty_right = 0
        dirty_bottom = 0
        for tile_box, ink_x, ink_y, _wrapped, measured, _bg_alpha, _spacing in plans:
            dirty_left = min(dirty_left, tile_box[0], ink_x - pad)
            dirty_top = min(dirty_top, tile_box[1], ink_y - pad)
            dirty_right = max(dirty_right, tile_box[2], ink_x + measured.text_w + pad)
            dirty_bottom = max(dirty_bottom, tile_box[3], ink_y + measured.text_h + pad)
        dirty_left = max(0, int(dirty_left))
        dirty_top = max(0, int(dirty_top))
        dirty_right = min(canvas_width, max(dirty_left + 1, int(dirty_right)))
        dirty_bottom = min(canvas_height, max(dirty_top + 1, int(dirty_bottom)))
        dirty_bbox = (dirty_left, dirty_top, dirty_right, dirty_bottom)

        tile_image = Image.new("RGBA", (dirty_right - dirty_left, dirty_bottom - dirty_top), (0, 0, 0, 0))
        draw = ImageDraw.Draw(tile_image)
        for tile_box, ink_x, ink_y, wrapped, measured, bg_alpha, spacing in plans:
            t_left, t_top, t_right, t_bottom = tile_box
            if bg_alpha > 0:
                draw.rounded_rectangle(
                    (
                        t_left - dirty_left,
                        t_top - dirty_top,
                        max(t_left + 1, t_right) - dirty_left,
                        max(t_top + 1, t_bottom) - dirty_top,
                    ),
                    radius=_BOX_RADIUS,
                    fill=(*_BG_RGB, bg_alpha),
                )
            _draw_multiline(
                draw,
                wrapped,
                measured,
                ink_x - dirty_left,
                ink_y - dirty_top,
                text_rgba=text_rgba,
                spacing=spacing,
                stroke_width=stroke_width,
                stroke_fill=stroke_fill,
            )

        self._hide_edit_buttons(edit_count)
        self._rendered_lines = tuple(lines)
        self._last_frame_cache = None
        self._last_tile = (size, tile_image, dirty_bbox)
        self.rendered_boxes = tuple(placed_boxes)
        self._render_key = render_key
        self._rendered_pos = region[:2]
        if activity:
            self._note_dialogue_activity()
        if self.window.state() != "withdrawn":
            hwnd = self._ensure_layered_style()
            self._blit_layered_tile(
                hwnd, region[0], region[1], size, self._fade_tile_image(tile_image), dirty_bbox,
            )
        self._sync_edit_button_opacity()

    def _plan_label(
        self, draw: ImageDraw.ImageDraw, translation: str, box, size, *,
        min_box_top: int = 0, placed_boxes=None, stroke_width: int,
        compact_background: bool = False, cover_source: bool = False,
        box_policy: str = "cover_box",
    ):
        translation = translation.translate(_INVISIBLE_RENDER_CHARS)
        left, top, right, bottom = box
        canvas_width, canvas_height = size
        base_size = max(11, min(22, round((bottom - top) * 0.72)))
        font_size = max(_MIN_FONT_SIZE, min(48, round(base_size * self._font_scale / 100)))
        target_width = max(1, min(canvas_width - 2 * _PAD_X, max(60, round(right - left))))
        spacing = 2
        effective_policy = _normalize_box_policy(box_policy, compact_background=compact_background)

        est_left = max(0, round(left))
        est_right = min(canvas_width, max(round(right), est_left + target_width + 2 * _PAD_X))
        local_min_top = _overlapping_min_top(placed_boxes, est_left, est_right, min_box_top)

        def _fit_for_min_top(bound_top: int):
            fit_bottom = bottom if effective_policy == HOOK_FALLBACK_POLICY else canvas_height
            max_region_h = max(1, fit_bottom - max(_PAD_Y, bound_top + _PAD_Y) - _PAD_Y)

            def _measure_size(candidate_size: int):
                font = _get_font(candidate_size)
                wrapped = _wrap_text(
                    draw, translation, font, target_width, stroke_width, size=candidate_size,
                )
                measured = _measure_multiline(draw, wrapped, candidate_size, spacing, stroke_width)
                return wrapped, measured

            top_layout = _measure_size(font_size)
            if top_layout[1].text_h <= max_region_h or font_size <= _MIN_FONT_SIZE:
                return top_layout

            low = _MIN_FONT_SIZE
            high = font_size - 1
            best_layout = None
            min_layout = None
            while low <= high:
                mid = (low + high) // 2
                layout = _measure_size(mid)
                if mid == _MIN_FONT_SIZE:
                    min_layout = layout
                if layout[1].text_h <= max_region_h:
                    best_layout = layout
                    low = mid + 1
                else:
                    high = mid - 1
            if best_layout is not None:
                return best_layout
            return min_layout if min_layout is not None else _measure_size(_MIN_FONT_SIZE)

        def _compute_tile_bounds(text_w: int, text_h: int, bound_top: int):
            ink_x = max(_PAD_X, min(round(left) + _PAD_X, canvas_width - text_w - _PAD_X))
            if effective_policy == "cover_box" or cover_source:
                t_left = max(0, min(round(left), ink_x - _PAD_X))
                t_right = min(canvas_width, max(round(right), ink_x + text_w + _PAD_X))
                uncovered_h = max(0, min(canvas_height, round(bottom)) - max(bound_top, round(top)))
                t_h = max(uncovered_h, text_h + 2 * _PAD_Y)
            else:
                t_left = max(0, ink_x - _PAD_X)
                t_right = min(canvas_width, ink_x + text_w + _PAD_X)
                t_h = text_h + 2 * _PAD_Y
            return ink_x, t_left, t_right, t_h

        if effective_policy == HOOK_FALLBACK_POLICY:
            top, bottom = round(top), round(bottom)
            wrapped, measured = _fit_for_min_top(top)
            available = bottom - top - 2 * _PAD_Y
            if measured.text_h > available:
                parts = wrapped.split("\n")
                # Only the drawn label is shortened. The full text is in history.
                keep = min(len(parts) - 1, max(0, available // _MIN_FONT_SIZE))
                while keep >= 0:
                    wrapped = "\n".join((*parts[:keep], "…"))
                    measured = _measure_multiline(draw, wrapped, _MIN_FONT_SIZE, spacing, stroke_width)
                    if measured.text_h <= available:
                        break
                    keep -= 1
            ink_x, tile_left, tile_right, tile_h = _compute_tile_bounds(measured.text_w, measured.text_h, top)
            tile_top = max(top, bottom - tile_h)
            bg_alpha = round(255 * self._bg_opacity / 100)
            return ((tile_left, tile_top, tile_right, bottom - 1), ink_x, tile_top + _PAD_Y,
                    wrapped, measured, bg_alpha, spacing)

        wrapped, measured = _fit_for_min_top(local_min_top)
        ink_x, tile_left, tile_right, tile_h = _compute_tile_bounds(
            measured.text_w, measured.text_h, local_min_top,
        )

        exact_min_top = _overlapping_min_top(placed_boxes, tile_left, tile_right, min_box_top)
        if exact_min_top != local_min_top:
            ink_x, tile_left, tile_right, tile_h = _compute_tile_bounds(
                measured.text_w, measured.text_h, exact_min_top,
            )
        if exact_min_top > local_min_top and exact_min_top + tile_h > canvas_height:
            wrapped, measured = _fit_for_min_top(exact_min_top)
            ink_x, tile_left, tile_right, tile_h = _compute_tile_bounds(
                measured.text_w, measured.text_h, exact_min_top,
            )
            post_min_top = _overlapping_min_top(placed_boxes, tile_left, tile_right, min_box_top)
            if post_min_top != exact_min_top:
                exact_min_top = post_min_top
                ink_x, tile_left, tile_right, tile_h = _compute_tile_bounds(
                    measured.text_w, measured.text_h, exact_min_top,
                )
        elif exact_min_top < local_min_top and measured.size < font_size:
            cand_wrapped, cand_measured = _fit_for_min_top(exact_min_top)
            cand_ink_x, cand_left, cand_right, cand_h = _compute_tile_bounds(
                cand_measured.text_w, cand_measured.text_h, exact_min_top,
            )
            cand_min_top = _overlapping_min_top(placed_boxes, cand_left, cand_right, min_box_top)
            if cand_min_top <= exact_min_top:
                wrapped, measured = cand_wrapped, cand_measured
                ink_x, tile_left, tile_right, tile_h = cand_ink_x, cand_left, cand_right, cand_h
                if cand_min_top != exact_min_top:
                    exact_min_top = cand_min_top
                    ink_x, tile_left, tile_right, tile_h = _compute_tile_bounds(
                        measured.text_w, measured.text_h, exact_min_top,
                    )

        limit_bottom = (
            min(canvas_height, round(bottom))
            if (effective_policy == "compact_bottom" and round(bottom) > exact_min_top + tile_h)
            else canvas_height
        )
        desired_top = max(0, round(top))
        max_top = max(0, limit_bottom - tile_h)
        if exact_min_top + tile_h <= canvas_height:
            tile_top = max(exact_min_top, min(desired_top, max_top))
        else:
            tile_top = min(exact_min_top, max(0, canvas_height - tile_h))
        tile_bottom = min(canvas_height, tile_top + tile_h)
        ink_y = max(_PAD_Y, tile_top + _PAD_Y)

        bg_alpha = 255 if cover_source else round(255 * self._bg_opacity / 100)
        tile_box = (
            int(tile_left),
            int(tile_top),
            int(max(tile_left + 1, tile_right)),
            int(max(tile_top + 1, tile_bottom)),
        )
        return (tile_box, ink_x, ink_y, wrapped, measured, bg_alpha, spacing)

    def _draw_label(
        self, draw: ImageDraw.ImageDraw, translation: str, box, size, *,
        min_box_top: int = 0, placed_boxes=None, text_rgba, stroke_width: int, stroke_fill,
        compact_background: bool = False, cover_source: bool = False,
        box_policy: str = "cover_box",
    ) -> tuple[int, int, int, int]:
        tile_box, ink_x, ink_y, wrapped, measured, bg_alpha, spacing = self._plan_label(
            draw, translation, box, size,
            min_box_top=min_box_top, placed_boxes=placed_boxes,
            stroke_width=stroke_width, compact_background=compact_background,
            cover_source=cover_source, box_policy=box_policy,
        )
        if bg_alpha > 0:
            draw.rounded_rectangle(tile_box, radius=_BOX_RADIUS, fill=(*_BG_RGB, bg_alpha))
        _draw_multiline(
            draw,
            wrapped,
            measured,
            ink_x,
            ink_y,
            text_rgba=text_rgba,
            spacing=spacing,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )
        return tile_box

    def _draw_edit_button(self, index, line, box, size):
        if index == len(self._edit_buttons):
            window = tk.Toplevel(self.window.master)
            window.withdraw()
            window.overrideredirect(True)
            window.attributes("-topmost", True)
            button = tk.Button(
                window, bg="#313244", fg="#f8fafc", activebackground="#45475a", activeforeground="#fff",
                relief="flat", bd=0, padx=8, pady=2, font=("Segoe UI", 9), cursor="hand2", takefocus=False,
            )
            button.pack(fill="both", expand=True)
            window.update_idletasks()
            hwnd = win32gui.GetAncestor(window.winfo_id(), win32con.GA_ROOT)
            # Only this small control receives input. Subtitle layers remain click-through.
            styles = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
            win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE, styles | win32con.WS_EX_NOACTIVATE)
            if self._exclude_edit_buttons:
                try:
                    set_capture_exclusion(window)
                except (OSError, RuntimeError, win32gui.error):
                    window.destroy()
                    return False
            self._edit_buttons.append((window, button, None))
        window, button, _position = self._edit_buttons[index]
        button.configure(text=self._edit_label, command=lambda selected=line: self._edit_speaker(selected))
        window.update_idletasks()
        dpi_scale = window.winfo_fpixels("1i") / 96.0
        button_width = max(round(56 * dpi_scale), button.winfo_reqwidth())
        button_height = max(round(22 * dpi_scale), button.winfo_reqheight())
        window.geometry(f"{button_width}x{button_height}")
        scale_x, scale_y = self.region[2] / size[0], self.region[3] / size[1]
        x = round(box[2] * scale_x) + 7
        y = round(box[1] * scale_y)
        if x + button_width > self.region[2]:
            x = max(0, round(box[0] * scale_x) - button_width - 7)
        position = x, max(0, min(y, self.region[3] - button_height))
        self._edit_buttons[index] = window, button, position
        if self.window.state() != "withdrawn":
            if window.state() == "withdrawn":
                window.deiconify()
            self._position_edit_button(window, position)
        return True

    def _position_edit_button(self, window, position):
        hwnd = win32gui.GetAncestor(window.winfo_id(), win32con.GA_ROOT)
        x, y = position
        win32gui.SetWindowPos(
            hwnd, win32con.HWND_TOPMOST, self.region[0] + x, self.region[1] + y, 0, 0,
            win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE,
        )

    def _hide_edit_buttons(self, start=0):
        for index in range(start, len(self._edit_buttons)):
            window, button, position = self._edit_buttons[index]
            if position is not None:
                window.withdraw()
                self._edit_buttons[index] = window, button, None

    def clear(self):
        self._cancel_idle_fade()
        self._fade_alpha = 1.0
        self._rendered_lines = ()
        self._render_key = None
        self._rendered_pos = None
        self.last_frame = None
        self.rendered_boxes = ()
        self._hide_edit_buttons()
        if self.region is not None and self.window.state() != "withdrawn":
            hwnd = self._ensure_layered_style()
            self._blit_empty(hwnd, self.region[0], self.region[1], max(1, self.region[2]), max(1, self.region[3]))

    def hide(self):
        self.clear()
        self.window.withdraw()
        self.region = None
        self._prepared = False
        self._close_surface()

    def close(self):
        self._cancel_idle_fade()
        self._close_surface()
        for window, _button, _position in self._edit_buttons:
            window.destroy()
        self.window.destroy()


class RegionPicker:
    """Asynchronous drag selection within screen bounds."""

    def __init__(self, parent, callback, prompt, cancel_label, *, region=None, preview=None,
                 exclude_from_capture=False, speaker_label: str = "Speaker"):
        self.callback = callback
        self.region = region if region is not None else virtual_screen_region()
        self._speaker_label = speaker_label
        self.start = None
        self.rect = None
        self.window = tk.Toplevel(parent)
        if exclude_from_capture:
            self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        self.window.attributes("-alpha", 0.5)
        self.window.attributes("-transparentcolor", _PICKER_TRANSPARENT_COLOR)
        x, y, width, height = self.region
        self.window.geometry(f"{width}x{height}")
        self.canvas = tk.Canvas(
            self.window, bg="#11111b", cursor="crosshair", bd=0, highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True)
        if preview is None:
            self.canvas.bind("<Button-1>", self._press)
            self.canvas.bind("<B1-Motion>", self._drag)
            self.canvas.bind("<ButtonRelease-1>", self._release)
        else:
            self.canvas.bind("<Configure>", lambda event: self._draw_preview(event, preview))

        bar = tk.Frame(self.window, bg="#181825", highlightbackground="#45475a", highlightthickness=1, padx=12, pady=5)
        prompt_label = tk.Label(
            bar, text=prompt, font=("Segoe UI", 11, "bold"),
            bg="#181825", fg="#f8fafc", wraplength=max(160, min(560, width - 140)),
        )
        prompt_label.pack(side="left", padx=(0, 10))
        cancel = tk.Button(
            self.window, name="cancel", text=cancel_label, command=lambda: self._finish(None),
            bg="#313244", fg="#ffffff", activebackground="#45475a", activeforeground="#ffffff",
            relief="flat", padx=10, pady=3, cursor="arrow",
        )
        cancel.pack(in_=bar, side="right")
        bar_x, bar_y = self._top_bar_position(self.region)
        bar.place(x=bar_x, y=bar_y, anchor="n")
        bar.lift()

        self.window.protocol("WM_DELETE_WINDOW", lambda: self._finish(None))
        self.window.bind("<Escape>", lambda _event: self._finish(None))
        self.window.update_idletasks()
        hwnd = win32gui.GetAncestor(self.window.winfo_id(), win32con.GA_ROOT)
        win32gui.SetWindowPos(hwnd, 0, x, y, 0, 0,
                              win32con.SWP_NOSIZE | win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE)
        if exclude_from_capture:
            try:
                set_capture_exclusion(self.window)
            except (OSError, RuntimeError):
                self.close()
                raise
            self.window.deiconify()
        self.window.grab_set()
        self.window.focus_force()

    @staticmethod
    def _top_bar_position(region):
        x, y, width, height = region
        px, py, pw, ph = primary_screen_region()
        overlap_left = max(x, px)
        overlap_right = min(x + width, px + pw)
        overlap_top = max(y, py)
        if width > pw and overlap_right - overlap_left >= pw // 2:
            bar_x = (overlap_left + overlap_right) // 2 - x
            anchor_x, anchor_y = (overlap_left + overlap_right) // 2, max(overlap_top, py + 1)
        else:
            bar_x = width // 2
            anchor_x, anchor_y = x + width // 2, y + height // 2
        bar_y = min(14, max(2, height // 8))
        try:
            monitor = win32api.MonitorFromPoint((int(anchor_x), int(anchor_y)), win32con.MONITOR_DEFAULTTONEAREST)
            work_top = win32api.GetMonitorInfo(monitor)["Work"][1]
            if work_top > y:
                bar_y = max(bar_y, min(height - 40, work_top - y + 12))
        except (OSError, win32gui.error):
            pass
        return bar_x, bar_y

    @staticmethod
    def _bboxes_overlap(first, second) -> bool:
        if not first or not second:
            return False
        return first[0] < second[2] and first[2] > second[0] and first[1] < second[3] and first[3] > second[1]

    def _draw_preview(self, event, preview):
        self.canvas.delete("crop-preview")
        for index, crop in preview:
            left, top, right, bottom = crop.box(event.width, event.height)
            self.canvas.create_rectangle(
                left, top, right, bottom, outline="#89b4fa", width=4,
                fill=_PICKER_TRANSPARENT_COLOR, tags="crop-preview",
            )
            crop_text_id = self.canvas.create_text(
                left + 8, top + 5, text=f"Crop {index}", anchor="nw",
                fill="#89b4fa", font=("Segoe UI", 16, "bold"), tags="crop-preview",
            )
            if crop.speaker_box is not None:
                name_left, name_top, name_right, name_bottom = crop.speaker_box.box(right - left, bottom - top)
                sx1, sy1 = left + name_left, top + name_top
                sx2, sy2 = left + name_right, top + name_bottom
                self.canvas.create_rectangle(
                    sx1, sy1, sx2, sy2,
                    outline="#f9e2af", width=3, tags="crop-preview",
                )
                speaker_y = sy1 + (2 if (sy2 - sy1) < 26 else 4)
                speaker_text_id = self.canvas.create_text(
                    sx1 + 6, speaker_y, text=self._speaker_label, anchor="nw",
                    fill="#f9e2af", font=("Segoe UI", 12, "bold"), tags="crop-preview",
                )
                crop_bbox = self.canvas.bbox(crop_text_id)
                speaker_bbox = self.canvas.bbox(speaker_text_id)
                if self._bboxes_overlap(crop_bbox, speaker_bbox):
                    self.canvas.coords(speaker_text_id, sx2 - 6, speaker_y)
                    self.canvas.itemconfigure(speaker_text_id, anchor="ne")
                    speaker_bbox = self.canvas.bbox(speaker_text_id)
                    if self._bboxes_overlap(crop_bbox, speaker_bbox) or (speaker_bbox and speaker_bbox[0] < sx1):
                        self.canvas.coords(speaker_text_id, sx1 + 6, speaker_y)
                        self.canvas.itemconfigure(speaker_text_id, anchor="nw")
                        speaker_bbox = self.canvas.bbox(speaker_text_id)
                        self.canvas.coords(crop_text_id, right - 8, top + 5)
                        self.canvas.itemconfigure(crop_text_id, anchor="ne")
                        crop_bbox = self.canvas.bbox(crop_text_id)
                        if self._bboxes_overlap(crop_bbox, speaker_bbox):
                            self.canvas.coords(crop_text_id, left + 8, bottom - 5)
                            self.canvas.itemconfigure(crop_text_id, anchor="sw")

    def _press(self, event):
        self.start = (event.x, event.y)
        self.rect = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline="#89b4fa", width=2, fill=_PICKER_TRANSPARENT_COLOR,
        )

    def _drag(self, event):
        if self.start is not None:
            self.canvas.coords(self.rect, *self.start, event.x, event.y)

    def _release(self, event):
        if self.start is None:
            return
        x, y, width, height = self.region
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        scale_x = width / (canvas_w if canvas_w > 1 else width)
        scale_y = height / (canvas_h if canvas_h > 1 else height)
        left, right = sorted(round(min(width, max(0, v * scale_x))) for v in (self.start[0], event.x))
        top, bottom = sorted(round(min(height, max(0, v * scale_y))) for v in (self.start[1], event.y))
        sel_w, sel_h = right - left, bottom - top
        result = (x + left, y + top, sel_w, sel_h)
        self._finish(result if sel_w >= _MIN_SELECTION_WIDTH and sel_h >= _MIN_SELECTION_HEIGHT else None)

    def _finish(self, region):
        self.close()
        self.callback(region)

    def close(self):
        self.window.destroy()
