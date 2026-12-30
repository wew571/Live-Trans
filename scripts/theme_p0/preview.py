"""Standalone Tk theme trial. Run with py -3.12 scripts/theme_p0/preview.py."""
from pathlib import Path
from random import Random
import sys
import tkinter as tk

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageTk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from frontend.performance_window import PerformanceHistory, SystemSnapshot

COLORS = ("#ffbb67", "#94f794", "#d599ff", "#78ceff", "#fff483", "#ff91b9")
NAMES = ("CPU", "GPU", "VRAM", "RAM", "TOKEN/S", "ĐỘ TRỄ")
BAR = "#261e35"


class Preview(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Live Trans   •   Thử giao diện Tết   /   P0")
        self.geometry("880x660")
        self.minsize(700, 520)
        self.bind("<Escape>", lambda _: self.destroy())
        self.images = {}
        for name, file in (("Pháo hoa", "fireworks.png"), ("Hoa đào", "sakura.png")):
            with Image.open(HERE.parents[1] / "frontend" / "assets" / file) as image:
                self.images[name] = image.convert("RGB")
        self.pending = None
        self.photo = None
        self.renders = 0
        self.paused = False
        self.time_s = 0
        self.random = Random(8)
        self.history = PerformanceHistory(clock=lambda: self.time_s)
        for _ in range(61):
            self.sample()

        bar = ctk.CTkFrame(self, height=52, corner_radius=0, fg_color=BAR)
        bar.pack(side="bottom", fill="x")
        self.theme = ctk.CTkSegmentedButton(
            bar, values=list(self.images), command=self.schedule,
            selected_color="#934467", selected_hover_color="#aa557a",
            fg_color="#443852", unselected_color="#443852", unselected_hover_color="#625174",
            text_color="white", font=("Segoe UI", 13, "bold"), height=30)
        self.theme.set("Pháo hoa")
        self.theme.pack(side="left", padx=16, pady=12)
        self.light = self.slider(bar, "Độ sáng", 25, 95, 74)
        self.blur = self.slider(bar, "Độ mờ", 0, 8, 1.5)
        self.pause = ctk.CTkButton(
            bar, text="Tạm dừng", width=96, height=30, command=self.toggle,
            fg_color="#ffd0dd", hover_color="#ffacc5", text_color="#3c2036",
            font=("Segoe UI", 13, "bold"))
        self.pause.pack(side="right", padx=16)
        self.canvas = tk.Canvas(self, highlightthickness=0, bg=BAR)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.schedule)
        self.after(1000, self.tick)

    def slider(self, bar, label, low, high, value):
        ctk.CTkLabel(bar, text=label, text_color="#f6edf9").pack(side="left", padx=(8, 6))
        slider = ctk.CTkSlider(bar, from_=low, to=high, width=104, command=self.schedule,
                               button_color="#ffd0dd", button_hover_color="#ffacc5",
                               progress_color="#c37498", fg_color="#564963")
        slider.set(value)
        slider.pack(side="left", padx=(0, 10))
        return slider

    def schedule(self, _event=None):
        if self.pending:
            self.after_cancel(self.pending)
        self.pending = self.after(75, self.render)

    def render(self):
        self.pending = None
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()

        picture = ImageOps.fit(self.images[self.theme.get()], (w, h), centering=(0.5, 0.15))
        picture = Image.blend(Image.new("RGB", (w, h), "#170e29"), picture, self.light.get()/100)
        glass = picture.filter(ImageFilter.GaussianBlur(self.blur.get()))
        mask = Image.new("L", (w, h))
        edges = ImageDraw.Draw(mask)
        tile = (w-36+8)/6
        middle = (h+128)//2
        self.charts = [(18, 156, w-18, middle), (18, middle+12, w-18, h-16)]
        for i in range(6):
            x = 18+i*tile
            edges.rounded_rectangle((x, 74, x+tile-8, 144), 11, 255)
        for rect in self.charts:
            edges.rounded_rectangle(rect, 12, 255)
        glass = Image.blend(glass, Image.new("RGB", (w, h), "#120b26"), 0.70)
        picture.paste(glass, mask=mask)
        draw = ImageDraw.Draw(picture, "RGBA")
        draw.rectangle((0, 0, w, 64), (21, 12, 36, 115))
        self.photo = ImageTk.PhotoImage(picture, master=self)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.text(22, 32, "Hiệu năng", 25)
        self.text(164, 34, "LIVE TRANS   /   THỬ NGHIỆM", 11, "#ffe6ec")
        self.values = []
        for i, label in enumerate(NAMES):
            x = 30+i*tile
            self.text(x, 93, label, 13, COLORS[i])
            self.values.append(self.text(x, 120, "", 20, mono=True))
        self.status = self.text(w-22, 32, "", 13, anchor="e")
        self.lines = []

        self.chart(0, "Từng lượt dịch", (4, 5), ("60", "45", "30", "15", "0"))
        self.chart(1, "Tài nguyên", (0, 1, 2, 3), ("100%", "75%", "50%", "25%", "0%"))
        self.renders += 1
        self.refresh()

    def text(self, x, y, value, size, color="white", anchor="w", mono=False):
        return self.canvas.create_text(x, y, text=value, anchor=anchor, fill=color,
                                       font=("Consolas" if mono else "Segoe UI", -size, "bold"))

    def chart(self, index, title, keys, labels):
        left, top, right, bottom = self.charts[index]
        self.text(left+16, top+21, title, 16)
        for n, key in enumerate(reversed(keys)):
            self.text(right-16-88*n, top+22, "● "+NAMES[key], 12, COLORS[key], anchor="e")
        x, y = left+61, top+50
        width, height = right-x-(69 if not index else 24), bottom-y-30
        for j, label in enumerate(labels):
            pos = y+j*height/4
            self.canvas.create_line(x, pos, x+width, pos, fill="#655470", dash=(2, 4))
            self.text(x-10, pos, label, 12, "#ded4ed", "e", True)
            if not index:
                self.text(x+width+10, pos, f"{2000-j*500}ms", 12, COLORS[5], mono=True)
        for j, label in enumerate(("−60s", "−45s", "−30s", "−15s", "Bây giờ")):
            self.text(x+j*width/4, bottom-14, label, 11, "#ded4ed",
                      "w" if j == 0 else "e" if j == 4 else "center")
        for key in keys:
            line = self.canvas.create_line(0, 0, 1, 1, fill=COLORS[key], width=2)
            self.lines.append((line, key, x, y, width, height))

    def sample(self):
        self.time_s += 1
        noise = self.random.uniform
        cpu, gpu = noise(8, 25), noise(27, 57)
        ram, vram = noise(69, 74), noise(58, 61)
        self.history.add_system(SystemSnapshot(cpu_percent=cpu, gpu_percent=gpu,
                                               ram_percent=ram, vram_percent=vram))
        self.history.add_translation(noise(30, 47), noise(340, 780), "Demo")

    def refresh(self):
        if self.photo is None:
            return
        samples = [s.snapshot for s in self.history.system_since(60)]
        translations = self.history.translations_since(60)
        series = [[getattr(s, key+"_percent") for s in samples]
                  for key in ("cpu", "gpu", "vram", "ram")]
        series.extend(([s.tokens_per_second for s in translations],
                       [s.latency_ms for s in translations]))
        for item, values, fmt in zip(self.values, series, ["{:.0f}%"]*4+["{:.1f}", "{:.0f} ms"]):
            self.canvas.itemconfigure(item, text=fmt.format(values[-1]))
        for line, key, x, y, width, height in self.lines:
            scale = (100, 100, 100, 100, 60, 2000)[key]
            points = [(x+i*width/60, y+height*(1-v/scale)) for i, v in enumerate(series[key])]
            self.canvas.coords(line, *points)
        state = "Đã tạm dừng" if self.paused else "Mỗi giây"
        self.canvas.itemconfigure(self.status, text=f"●   Dữ liệu mô phỏng   ·   {state}")

    def toggle(self):
        self.paused = not self.paused
        self.pause.configure(text="Tiếp tục" if self.paused else "Tạm dừng")
        self.refresh()

    def tick(self):
        if not self.paused:
            self.sample()
            self.refresh()
        self.after(1000, self.tick)


if __name__ == "__main__":
    Preview().mainloop()
