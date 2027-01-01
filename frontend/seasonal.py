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


class GlassLabel(ctk.CTkLabel):
    """Use CTk's label for layout and bindings, but paint text on the same canvas as the scene."""

    def show_scene(self):
        if not hasattr(self, "_caption"):
            self._caption = self._canvas.create_text(0, 0)
            tk.Misc.tkraise(self._canvas)
        self._sync_caption()

    def _sync_caption(self):
        label = self._label
        width, height = self.winfo_width(), self.winfo_height()
        anchor = str(label.cget("anchor"))
        x = 1 if anchor == "w" else width - 1 if anchor == "e" else width / 2
        color = "disabledforeground" if str(label.cget("state")) == "disabled" else "foreground"
        self._canvas.coords(self._caption, x, height / 2)
        self._canvas.itemconfigure(self._caption, text=label.cget("text"), fill=label.cget(color),
                                   anchor=anchor, justify=label.cget("justify"),
                                   font=label.cget("font"), width=label.cget("wraplength"))
        self._canvas.tag_raise(self._caption)

    def configure(self, require_redraw=False, **kwargs):
        if (kwargs and not require_redraw and kwargs.keys() <= {"text", "text_color"}
                and kwargs.get("text", self._text) == self._text
                and kwargs.get("text_color", self._text_color) == self._text_color):
            return
        super().configure(require_redraw=require_redraw, **kwargs)
        if hasattr(self, "_caption"):
            self._sync_caption()


class Backdrop:
    """Keep one resized source per window and update crops only on layout changes."""

    def __init__(self, window, name=FIREWORKS, *, controls=False):
        self.window = window
        self.name = name
        self.controls = controls
        self.image = None
        self.layers = {}
        self.pending = None
        window.bind("<Configure>", self._changed, add="+")
        window.bind("<Map>", self._changed, add="+")
        window.bind("<Destroy>", self._destroy, add="+")

    def add(self, widget, opacity=0.55):
        if isinstance(widget, (ctk.CTkFrame, GlassLabel)):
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

    def _track_control(self, widget):
        # A child may map before its frame. Resolve transparent ancestors first.
        parent = widget.master
        if parent not in self.layers and isinstance(parent, ctk.CTkFrame):
            self._track_control(parent)
        if parent not in self.layers:
            return
        strength = self.layers[parent][1]
        if isinstance(widget, GlassLabel):
            self.add(widget, strength)
        elif isinstance(widget, ctk.CTkSwitch):
            self.add(widget._bg_canvas, strength)
            self.add(widget._canvas, strength)
            widget._text_label.configure(compound="center")
            self.add(widget._text_label, strength)
        elif isinstance(widget, (ctk.CTkButton, ctk.CTkProgressBar, ctk.CTkOptionMenu)):
            self.add(widget._canvas, strength)
        elif (isinstance(widget, ctk.CTkFrame) and not isinstance(widget, ctk.CTkSegmentedButton)
              and widget.cget("fg_color") == "transparent"):
            self.add(widget, strength)

    def _changed(self, event):
        if (self.controls and event.type == tk.EventType.Map and event.widget not in self.layers
                and isinstance(event.widget, ctk.CTkBaseClass)):
            self._track_control(event.widget)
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
            if (isinstance(widget, ctk.CTkFrame) and widget.cget("corner_radius")
                    and widget.cget("fg_color") != "transparent" and strength >= 0.65):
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
                elif isinstance(widget, GlassLabel):
                    widget.show_scene()
            else:
                target.configure(image=photo)
            target.wallpaper = photo
            self.layers[widget] = (target, strength, box)
