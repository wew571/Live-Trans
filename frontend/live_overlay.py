import ctypes
import sys
import tkinter as tk

import win32con
import win32gui
from win32api import GetSystemMetrics

from core.ocr_settings import DEFAULT_TRANSLATION_COLOR


_TRANSPARENT_COLOR = "#ff00ff"
_SUBTITLE_BACKGROUND_OPACITY = 0.70
_WDA_EXCLUDEFROMCAPTURE = 0x11


def primary_screen_region():
    """Return the primary display's bounds in the DPI-aware UI's screen pixels."""
    return 0, 0, GetSystemMetrics(0), GetSystemMetrics(1)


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
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    set_affinity = user32.SetWindowDisplayAffinity
    set_affinity.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    get_affinity = user32.GetWindowDisplayAffinity
    get_affinity.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
    affinity = ctypes.c_uint()
    requested = _WDA_EXCLUDEFROMCAPTURE if enabled else 0
    if not set_affinity(hwnd, requested):
        raise ctypes.WinError(ctypes.get_last_error())
    if not get_affinity(hwnd, ctypes.byref(affinity)):
        raise ctypes.WinError(ctypes.get_last_error())
    if affinity.value != requested:
        raise RuntimeError("Windows did not apply the requested capture exclusion.")


class LiveOverlay:
    """Display-only layers that keep subtitle text opaque above translucent backgrounds."""

    def __init__(self, parent):
        self.background_window, self.background_canvas = self._create_layer(parent)
        self.background_window.attributes("-alpha", _SUBTITLE_BACKGROUND_OPACITY)
        self.window, self.canvas = self._create_layer(parent)
        self.region = None
        self._translation_color = DEFAULT_TRANSLATION_COLOR
        self._edit_speaker = None
        self._edit_buttons = []
        self._edit_label = ""
        self._exclude_edit_buttons = False

    def set_speaker_editor(self, callback, label):
        self._edit_speaker = callback
        self._edit_label = label

    def set_translation_color(self, color):
        color = (color or DEFAULT_TRANSLATION_COLOR).lower()
        if color == self._translation_color:
            return
        self._translation_color = color
        # Keep the chosen text color distinct from the foreground layer's transparency key.
        transparent = "#00ff00" if color == _TRANSPARENT_COLOR else _TRANSPARENT_COLOR
        self.window.attributes("-transparentcolor", transparent)
        self.window.configure(background=transparent)
        self.canvas.configure(background=transparent)
        self.canvas.itemconfigure("subtitle_text", fill=color)

    @staticmethod
    def _create_layer(parent):
        window = tk.Toplevel(parent)
        window.withdraw()
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        window.attributes("-transparentcolor", _TRANSPARENT_COLOR)
        window.configure(background=_TRANSPARENT_COLOR)
        canvas = tk.Canvas(window, background=_TRANSPARENT_COLOR, bd=0, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        return window, canvas

    def prepare(self, region, *, exclude_from_capture=True):
        self.hide()
        if exclude_from_capture != self._exclude_edit_buttons:
            for window, _button, _position in self._edit_buttons:
                window.destroy()
            self._edit_buttons.clear()
        self._exclude_edit_buttons = exclude_from_capture
        x, y, width, height = region
        try:
            for window in (self.background_window, self.window):
                window.geometry(f"{width}x{height}")
                window.deiconify()
                window.update_idletasks()
                # Tk's client is inside the native top-level wrapper.
                hwnd = win32gui.GetAncestor(window.winfo_id(), win32con.GA_ROOT)
                self._position(hwnd, x, y)
                styles = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
                win32gui.SetWindowLong(
                    hwnd, win32con.GWL_EXSTYLE,
                    styles | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_NOACTIVATE,
                )
            self.set_capture_exclusion(exclude_from_capture)
            self.window.lift(self.background_window)
        except (OSError, RuntimeError, win32gui.error):
            self.hide()
            raise
        self.region = region

    def set_capture_exclusion(self, enabled):
        for window in (self.background_window, self.window):
            set_capture_exclusion(window, enabled)

    @staticmethod
    def _position(hwnd, x, y):
        # Tk interprets negative geometry offsets relative to the far edge.
        win32gui.SetWindowPos(hwnd, 0, x, y, 0, 0,
                              win32con.SWP_NOSIZE | win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE)

    def move(self, region):
        x, y, _, _ = region
        for window in (self.background_window, self.window):
            hwnd = win32gui.GetAncestor(window.winfo_id(), win32con.GA_ROOT)
            self._position(hwnd, x, y)
        self.region = region
        for window, _button, position in self._edit_buttons:
            if position is not None:
                self._position_edit_button(window, position)

    def set_visible(self, visible):
        if visible and self.window.state() == "withdrawn":
            self.background_window.deiconify()
            self.window.deiconify()
            self.window.lift(self.background_window)
        elif not visible and self.window.state() != "withdrawn":
            self.window.withdraw()
            self.background_window.withdraw()
        for window, _button, position in self._edit_buttons:
            if visible and position is not None:
                if window.state() == "withdrawn":
                    window.deiconify()
                    self._position_edit_button(window, position)
            elif window.state() != "withdrawn":
                window.withdraw()

    def render(self, region, lines):
        if region != self.region:
            return
        self.canvas.delete("all")
        self.background_canvas.delete("all")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        # Tk reports 1px for a canvas before its first layout pass.
        size = (width if width > 1 else region[2], height if height > 1 else region[3])
        edit_count = 0
        for line in lines:
            if not line.translation.strip():
                continue
            left, top, right, bottom = canvas_box(line.box, region, size)
            visible_box = self._draw_label(
                line.translation, (left, top, right, bottom), size,
                compact_background=getattr(line, "compact_background", False),
                cover_source=getattr(line, "cover_source", False),
            )
            if self._edit_speaker is not None and getattr(line, "role", "") == "speaker":
                if self._draw_edit_button(edit_count, line, visible_box, size):
                    edit_count += 1
        self._hide_edit_buttons(edit_count)

    def _draw_label(self, translation, box, size, *, compact_background=False, cover_source=False):
        left, top, right, bottom = box
        canvas_width, canvas_height = size
        font_size = max(11, min(24, round((bottom - top) * 0.75)))
        padding = 3
        width = max(1, min(canvas_width - 2 * padding, max(120, right - left)))
        x = max(padding, min(left + padding, canvas_width - width - padding))
        y = max(padding, top + padding)
        text = self.canvas.create_text(
            x, y, text=translation, anchor="nw", width=width,
            font=("Segoe UI", -font_size), fill=self._translation_color, tags=("subtitle_text",),
        )
        text_x1, text_y1, text_x2, text_y2 = self.canvas.bbox(text)
        limit = min(bottom, canvas_height) if compact_background else canvas_height
        offset = max(0, text_y2 + padding - limit)
        self.canvas.move(text, 0, -offset)
        if compact_background:
            left, top, right, bottom = text_x1, text_y1 - offset, text_x2, text_y2 - offset
        layer = self.canvas if cover_source else self.background_canvas
        tile = layer.create_rectangle(
            max(0, min(left, text_x1 - padding)),
            max(0, min(top, text_y1 - padding - offset)),
            min(canvas_width, max(right, text_x2 + padding)),
            min(canvas_height, max(bottom, text_y2 + padding - offset)),
            fill="#161925", outline="",
        )
        if cover_source:
            layer.tag_lower(tile, text)
        return self.canvas.bbox(text)

    def _draw_edit_button(self, index, line, box, size):
        button_width, button_height = 78, 23
        if index == len(self._edit_buttons):
            window = tk.Toplevel(self.window.master)
            window.withdraw()
            window.overrideredirect(True)
            window.attributes("-topmost", True)
            window.geometry(f"{button_width}x{button_height}")
            button = tk.Button(
                window, bg="#313244", fg="#f8fafc", activebackground="#45475a", activeforeground="#fff",
                relief="flat", font=("Segoe UI", 9), cursor="hand2", takefocus=False,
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
        self.canvas.delete("all")
        self.background_canvas.delete("all")
        self._hide_edit_buttons()

    def hide(self):
        self.clear()
        self.window.withdraw()
        self.background_window.withdraw()
        self.region = None

    def close(self):
        for window, _button, _position in self._edit_buttons:
            window.destroy()
        self.window.destroy()
        self.background_window.destroy()


class RegionPicker:
    """Asynchronous drag selection within screen bounds."""

    def __init__(self, parent, callback, prompt, cancel_label, *, region=None, preview=None,
                 exclude_from_capture=False):
        self.callback = callback
        self.region = region if region is not None else primary_screen_region()
        self.start = None
        self.rect = None
        self.window = tk.Toplevel(parent)
        if exclude_from_capture:
            self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.attributes("-topmost", True)
        self.window.attributes("-alpha", 0.5)
        self.window.attributes("-transparentcolor", _TRANSPARENT_COLOR)
        x, y, width, height = self.region
        self.window.geometry(f"{width}x{height}")
        self.canvas = tk.Canvas(
            self.window, bg="#11111b", cursor="crosshair", bd=0, highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.create_text(
            20, 20, anchor="nw", text=prompt, font=("Segoe UI", 14, "bold"), fill="white"
        )
        if preview is None:
            self.canvas.bind("<Button-1>", self._press)
            self.canvas.bind("<B1-Motion>", self._drag)
            self.canvas.bind("<ButtonRelease-1>", self._release)
        else:
            self.canvas.bind("<Configure>", lambda event: self._draw_preview(event, preview))
        cancel = tk.Button(
            self.window, name="cancel", text=cancel_label, command=lambda: self._finish(None),
            bg="#313244", fg="#ffffff", activebackground="#45475a", activeforeground="#ffffff",
            relief="flat", padx=10, pady=3, cursor="arrow",
        )
        cancel.place(relx=1, rely=1, x=-12, y=-12, anchor="se")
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

    def _draw_preview(self, event, preview):
        self.canvas.delete("crop-preview")
        for index, crop in preview:
            left, top, right, bottom = crop.box(event.width, event.height)
            self.canvas.create_rectangle(
                left, top, right, bottom, outline="#89b4fa", width=4,
                fill=_TRANSPARENT_COLOR, tags="crop-preview",
            )
            self.canvas.create_text(
                left + 8, top + 5, text=f"Crop {index}", anchor="nw",
                fill="#89b4fa", font=("Segoe UI", 16, "bold"), tags="crop-preview",
            )
            if crop.speaker_box is not None:
                name_left, name_top, name_right, name_bottom = crop.speaker_box.box(right - left, bottom - top)
                self.canvas.create_rectangle(
                    left + name_left, top + name_top, left + name_right, top + name_bottom,
                    outline="#f9e2af", width=3, tags="crop-preview",
                )

    def _press(self, event):
        self.start = (event.x, event.y)
        self.rect = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline="#89b4fa", width=2, fill=_TRANSPARENT_COLOR,
        )

    def _drag(self, event):
        if self.start is not None:
            self.canvas.coords(self.rect, *self.start, event.x, event.y)

    def _release(self, event):
        if self.start is None:
            return
        x, y, width, height = self.region
        scale_x = width / self.canvas.winfo_width()
        scale_y = height / self.canvas.winfo_height()
        left, right = sorted(round(min(width, max(0, v * scale_x))) for v in (self.start[0], event.x))
        top, bottom = sorted(round(min(height, max(0, v * scale_y))) for v in (self.start[1], event.y))
        result = (x + left, y + top, right - left, bottom - top)
        self._finish(result if right > left and bottom > top else None)

    def _finish(self, region):
        self.close()
        self.callback(region)

    def close(self):
        self.window.destroy()
