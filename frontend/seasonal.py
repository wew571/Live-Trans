"""Paint one aligned, static scene across native Tk and CustomTkinter surfaces."""
from functools import lru_cache
import tkinter as tk

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageTk

from core.config import ASSETS_DIR

FIREWORKS = "fireworks.png"
SAKURA = "sakura.png"
METRICS = dict(cpu="#ffbb67", gpu="#94f794", vram="#d599ff", ram="#78ceff",
               tps="#fff483", latency="#ff91b9")
INK = "#fff7fc"


@lru_cache(maxsize=2)
def _source(name):
    with Image.open(ASSETS_DIR / name) as original:
        return original.convert("RGB")


def scene(name, size):
    image = ImageOps.fit(_source(name), size, centering=(0.5, 0.14))
    return image.filter(ImageFilter.GaussianBlur(0.55 if size[1] < 80 else 1.25))


class Backdrop:
    """Keep one resized source per window and update crops only on layout changes."""

    def __init__(self, window, name=FIREWORKS):
        self.window = window
        self.name = name
        self.image = None
        self.layers = {}
        self.pending = None
        window.bind("<Configure>", self._changed, add="+")
        window.bind("<Map>", self._changed, add="+")
        window.bind("<Destroy>", self._destroy, add="+")

    def add(self, widget, opacity=0.55):
        if isinstance(widget, ctk.CTkFrame):
            # CTkFrame forwards pointer events to its drawing canvas. Keep that
            # canvas as the hit target, including on the draggable HUD.
            target = widget._canvas
        elif isinstance(widget, (tk.Canvas, tk.Label)):
            target = widget
        else:
            target = tk.Label(widget, bd=0, highlightthickness=0)
            target.place(x=0, y=0, relwidth=1, relheight=1)
            target.lower()
        self.layers[widget] = (target, opacity, None)
        self._schedule()

    def _destroy(self, event):
        if event.widget is self.window and self.pending:
            self.window.after_cancel(self.pending)
            self.pending = None
        self.layers.pop(event.widget, None)

    def _changed(self, event):
        if event.widget is self.window or event.widget in self.layers:
            self._schedule()

    def _schedule(self):
        if self.pending is None:
            self.pending = self.window.after(32, self.paint)

    def paint(self):
        self.pending = None
        root = self.window
        size = root.winfo_width(), root.winfo_height()
        if min(size) <= 1 or not root.winfo_ismapped():
            return
        resized = self.image is None or self.image.size != size
        if resized:
            self.image = scene(self.name, size)
        origin = root.winfo_rootx(), root.winfo_rooty()
        for widget, (target, strength, previous) in self.layers.items():
            if not widget.winfo_ismapped():
                if resized:
                    self.layers[widget] = (target, strength, None)
                continue
            x = widget.winfo_rootx() - origin[0]
            y = widget.winfo_rooty() - origin[1]
            w, h = widget.winfo_width(), widget.winfo_height()
            box = x, y, x+w, y+h
            if not resized and previous == box:
                continue
            crop = self.image.crop(box)
            tinted = Image.blend(crop, Image.new("RGB", crop.size, "#170e29"), strength)
            if isinstance(widget, ctk.CTkFrame) and widget.cget("corner_radius") and strength >= 0.65:
                mask = Image.new("L", (w, h))
                pen = ImageDraw.Draw(mask)
                pen.rounded_rectangle((0, 0, w-1, h-1), 8, fill=255)
                base = Image.blend(crop, Image.new("RGB", crop.size, "#170e29"), 0.38)
                base.paste(tinted, mask=mask)
                tinted = base
                ImageDraw.Draw(tinted, "RGBA").rounded_rectangle(
                    (0, 0, w-1, h-1), 8, outline=(255, 208, 227, 50))
            photo = ImageTk.PhotoImage(tinted, master=root)
            if isinstance(target, tk.Canvas):
                target.delete("wallpaper")
                target.create_image(0, 0, anchor="nw", image=photo, tags="wallpaper")
                if target is widget:
                    target.tag_lower("wallpaper")
            else:
                target.configure(image=photo)
            target.wallpaper = photo
            self.layers[widget] = (target, strength, box)
