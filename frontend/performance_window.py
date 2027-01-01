"""Cửa sổ "Hiệu năng": biểu đồ CPU / GPU / VRAM / RAM và token/s, độ trễ của từng lượt dịch."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from time import monotonic
import tkinter as tk
from typing import Callable

import customtkinter as ctk

from frontend.seasonal import Backdrop, GlassLabel, METRICS, INK
from core.config import APP_ICON_PATH, APP_NAME
from core.live.system_monitor import SystemSnapshot

MAX_AGE_S = 15 * 60.0
RANGES_S = (60, 300, 900)
WINDOW_SIZE = (700, 520)

BG = "#11111b"
CARD = "#181825"
BORDER = "#313244"
GRID = "#4e3d57"
TEXT = "#cdd6f4"
SUBTEXT = "#a6adc8"
MUTED = "#7f849c"
FAINT = "#b9a9c6"
OFF = "#585b70"
GREEN = "#a6e3a1"
YELLOW = "#f9e2af"
RED = "#f38ba8"
BLUE = "#89b4fa"
MAUVE = "#cba6f7"
PEACH = "#fab387"
TEAL = "#94e2d5"

LABELS = {
    "VI": {
        "title": "Hiệu năng",
        "live": "Đang cập nhật",
        "paused": "Tạm dừng",
        "ranges": ("1 phút", "5 phút", "15 phút"),
        "pause": "Tạm dừng",
        "resume": "Tiếp tục",
        "tps": "TOKEN/S",
        "latency": "ĐỘ TRỄ",
        "avg": "TB {value}",
        "p95": "p95 {value}",
        "none": "Chưa dịch",
        "translations": "TỪNG LƯỢT DỊCH",
        "legend_latency": "Độ trễ",
        "legend_tps": "Token/s",
        "empty": "Chưa có lượt dịch trong khoảng thời gian này",
        "recent": "GẦN ĐÂY",
        "cols": ("Lúc", "Nguồn", "t/s", "Trễ"),
        "resources": "TÀI NGUYÊN",
        "now": "bây giờ",
        "count": "{count} lượt dịch",
        "sampling": "Lấy mẫu 1 giây/lần",
        "no_gpu": "Không đọc được GPU (cần NVIDIA)",
    },
    "EN": {
        "title": "Performance",
        "live": "Live",
        "paused": "Paused",
        "ranges": ("1 min", "5 min", "15 min"),
        "pause": "Pause",
        "resume": "Resume",
        "tps": "TOKENS/S",
        "latency": "LATENCY",
        "avg": "Avg {value}",
        "p95": "p95 {value}",
        "none": "No translations",
        "translations": "PER TRANSLATION",
        "legend_latency": "Latency",
        "legend_tps": "Tokens/s",
        "empty": "No translations in this time range",
        "recent": "RECENT",
        "cols": ("When", "Source", "t/s", "Lat."),
        "resources": "RESOURCES",
        "now": "now",
        "count": "{count} translations",
        "sampling": "Sampled once per second",
        "no_gpu": "GPU metrics unavailable (NVIDIA only)",
    },
}


def metric_color(percent: float | None) -> str:
    if percent is None:
        return OFF
    if percent >= 85.0:
        return RED
    if percent >= 70.0:
        return YELLOW
    return GREEN


def latency_color(latency_ms: float | None) -> str:
    if latency_ms is None:
        return MUTED
    if latency_ms >= 2000.0:
        return RED
    if latency_ms >= 800.0:
        return YELLOW
    return GREEN


def format_latency(latency_ms: float | None) -> str:
    if latency_ms is None:
        return "— ms"
    if latency_ms >= 1000.0:
        return f"{latency_ms / 1000.0:.2f}s"
    return f"{latency_ms:.0f}ms"


def percentile(values, pct: float) -> float | None:
    """Nearest-rank percentile; None when there are no values."""
    ordered = sorted(values)
    if not ordered:
        return None
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


@dataclass(frozen=True)
class SystemSample:
    at: float
    snapshot: SystemSnapshot


@dataclass(frozen=True)
class TranslationSample:
    at: float
    tokens_per_second: float | None
    latency_ms: float | None
    source: str


@dataclass(frozen=True)
class TranslationSummary:
    count: int = 0
    tps_avg: float | None = None
    tps_min: float | None = None
    latency_p50: float | None = None
    latency_p95: float | None = None


class PerformanceHistory:
    """In-memory rolling history (15 minutes) of system samples and completed translations."""

    def __init__(self, *, max_age_s: float = MAX_AGE_S, clock: Callable[[], float] = monotonic):
        self.max_age_s = max_age_s
        self.clock = clock
        self._system: deque[SystemSample] = deque()
        self._translations: deque[TranslationSample] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.max_age_s
        for items in (self._system, self._translations):
            while items and items[0].at < cutoff:
                items.popleft()

    def add_system(self, snapshot: SystemSnapshot) -> None:
        now = self.clock()
        self._system.append(SystemSample(now, snapshot))
        self._prune(now)

    def add_translation(self, tokens_per_second: float | None, latency_ms: float | None, source: str) -> None:
        if tokens_per_second is None and latency_ms is None:
            return
        now = self.clock()
        self._translations.append(TranslationSample(now, tokens_per_second, latency_ms, source))
        self._prune(now)

    def system_since(self, window_s: float) -> list[SystemSample]:
        cutoff = self.clock() - window_s
        return [s for s in self._system if s.at >= cutoff]

    def translations_since(self, window_s: float) -> list[TranslationSample]:
        cutoff = self.clock() - window_s
        return [s for s in self._translations if s.at >= cutoff]

    def latest_system(self) -> SystemSnapshot | None:
        return self._system[-1].snapshot if self._system else None

    def latest_translation(self) -> TranslationSample | None:
        return self._translations[-1] if self._translations else None

    def recent_translations(self, limit: int) -> list[TranslationSample]:
        return list(self._translations)[-limit:][::-1]

    def summary(self, window_s: float) -> TranslationSummary:
        items = self.translations_since(window_s)
        tps = [s.tokens_per_second for s in items if s.tokens_per_second is not None]
        lat = [s.latency_ms for s in items if s.latency_ms is not None]
        return TranslationSummary(
            count=len(items),
            tps_avg=sum(tps) / len(tps) if tps else None,
            tps_min=min(tps) if tps else None,
            latency_p50=percentile(lat, 50),
            latency_p95=percentile(lat, 95),
        )


def _blend(color: str, background: str = CARD, amount: float = 0.28) -> str:
    fg = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    bg = [int(background[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(b + (f - b) * amount):02x}" for f, b in zip(fg, bg))


_METRICS = (
    ("cpu", "CPU", METRICS["cpu"], lambda s: s.cpu_percent),
    ("gpu", "GPU", METRICS["gpu"], lambda s: s.gpu_percent),
    ("vram", "VRAM", METRICS["vram"], lambda s: s.vram_percent),
    ("ram", "RAM", METRICS["ram"], lambda s: s.ram_percent),
)


class PerformanceWindow(ctk.CTkToplevel):
    RECENT_ROWS = 7

    def __init__(self, parent, history: PerformanceHistory, lang: str = "VI", *, on_close=None):
        super().__init__(parent)
        self.history = history
        self.lang = lang if lang in LABELS else "VI"
        self.range_s = RANGES_S[0]
        self.paused = False
        self._on_close = on_close
        self.configure(fg_color=BG)
        self.geometry(f"{WINDOW_SIZE[0]}x{WINDOW_SIZE[1]}")
        self.resizable(False, False)
        # Owned by the control panel so it always stays above it, even when the panel is clicked.
        self.transient(parent)
        self.attributes("-topmost", True)
        try:
            self.iconbitmap(str(APP_ICON_PATH))
        except tk.TclError:
            pass
        # CTk schedules its default Windows icon 200 ms after constructing a toplevel.
        self.after(250, self._restore_app_icon)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _event: self.close())
        self._theme = Backdrop(self, controls=True)
        self._build()
        self.set_language(self.lang)
        self.lift()
        self.focus_force()

    # ── layout ──────────────────────────────────────────────────────────────
    def _card(self, master, **grid):
        frame = ctk.CTkFrame(master, fg_color=CARD, corner_radius=8, border_width=1, border_color=BORDER)
        frame.grid(**grid)
        self._theme.add(frame, 0.84)
        return frame

    def _canvas(self, master, height: int) -> tk.Canvas:
        canvas = tk.Canvas(master, height=height, background=CARD, highlightthickness=0, borderwidth=0)
        canvas.bind("<Configure>", lambda _event: self.refresh(force=True))
        return canvas

    def _build(self) -> None:
        small = ctk.CTkFont(family="Segoe UI", size=10, weight="bold")
        mono = ctk.CTkFont(family="Consolas", size=10)
        self.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 6))
        self.title_label = GlassLabel(header, text="", font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
                                        text_color=TEXT)
        self.title_label.pack(side="left")
        self.pause_button = ctk.CTkButton(
            header, text="", width=74, height=24, corner_radius=6, font=small,
            fg_color=BORDER, hover_color="#45475a", text_color=TEXT, command=self.toggle_pause,
        )
        self.pause_button.pack(side="right")
        self.range_buttons = ctk.CTkSegmentedButton(
            header, values=list(LABELS[self.lang]["ranges"]), height=24, font=small, command=self._select_range,
        )
        self.range_buttons.pack(side="right", padx=8)
        self.live_label = GlassLabel(header, text="", font=small, text_color=GREEN)
        self.live_label.pack(side="right", padx=4)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=10)
        body.grid_columnconfigure(0, weight=1)

        cards = ctk.CTkFrame(body, fg_color="transparent")
        cards.grid(row=0, column=0, sticky="ew")
        self.metric_values: dict[str, ctk.CTkLabel] = {}
        self.metric_titles: dict[str, ctk.CTkLabel] = {}
        self.sparklines: dict[str, tk.Canvas] = {}
        self.metric_hints: dict[str, ctk.CTkLabel] = {}
        keys = [m[0] for m in _METRICS] + ["tps", "latency"]
        for col, key in enumerate(keys):
            cards.grid_columnconfigure(col, weight=1, uniform="metric")
            card = self._card(cards, row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 3, 0 if col == 5 else 3))
            title = GlassLabel(card, text=key.upper(), height=14, font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
                                 text_color=METRICS[key], anchor="w")
            title.pack(fill="x", padx=8, pady=(5, 0))
            value = GlassLabel(card, text="—", height=22, anchor="w",
                                 font=ctk.CTkFont(family="Consolas", size=16, weight="bold"), text_color=OFF)
            value.pack(fill="x", padx=8)
            self.metric_titles[key] = title
            self.metric_values[key] = value
            if key in ("tps", "latency"):
                hint = GlassLabel(card, text="", height=22, anchor="w", font=mono, text_color=FAINT)
                hint.pack(fill="x", padx=8, pady=(0, 5))
                self.metric_hints[key] = hint
            else:
                spark = self._canvas(card, 20)
                spark.pack(fill="x", padx=8, pady=(1, 7))
                self.sparklines[key] = spark

        middle = ctk.CTkFrame(body, fg_color="transparent")
        middle.grid(row=1, column=0, sticky="ew", pady=8)
        middle.grid_columnconfigure(0, weight=5)
        middle.grid_columnconfigure(1, weight=3)
        chart_card = self._card(middle, row=0, column=0, sticky="nsew", padx=(0, 4))
        chart_head = ctk.CTkFrame(chart_card, fg_color="transparent")
        chart_head.pack(fill="x", padx=8, pady=(5, 0))
        self.translations_title = GlassLabel(chart_head, text="", height=16, font=small, text_color=SUBTEXT)
        self.translations_title.pack(side="left")
        self.legend_tps = GlassLabel(chart_head, text="", height=16, font=mono, text_color=METRICS["tps"])
        self.legend_tps.pack(side="right")
        self.legend_latency = GlassLabel(chart_head, text="", height=16, font=mono, text_color=METRICS["latency"])
        self.legend_latency.pack(side="right", padx=8)
        self.translation_chart = self._canvas(chart_card, 180)
        self.translation_chart.pack(fill="both", padx=6, pady=(2, 6))

        recent_card = self._card(middle, row=0, column=1, sticky="nsew", padx=(4, 0))
        self.recent_title = GlassLabel(recent_card, text="", height=16, font=small, text_color=SUBTEXT, anchor="w")
        self.recent_title.pack(fill="x", padx=8, pady=(5, 2))
        table = ctk.CTkFrame(recent_card, fg_color="transparent")
        table.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        self.recent_headers: list[ctk.CTkLabel] = []
        self.recent_cells: list[list[ctk.CTkLabel]] = []
        for col, weight in enumerate((2, 3, 2, 2)):
            table.grid_columnconfigure(col, weight=weight)
            header_cell = GlassLabel(table, text="", height=18, anchor="w", font=ctk.CTkFont(family="Segoe UI", size=10),
                                       text_color=FAINT)
            header_cell.grid(row=0, column=col, sticky="ew")
            self.recent_headers.append(header_cell)
        for row in range(self.RECENT_ROWS):
            cells = []
            for col in range(4):
                cell = GlassLabel(table, text="", height=20, anchor="w", font=mono, text_color=TEXT)
                cell.grid(row=row + 1, column=col, sticky="ew")
                cells.append(cell)
            self.recent_cells.append(cells)

        system_card = self._card(body, row=2, column=0, sticky="ew")
        system_head = ctk.CTkFrame(system_card, fg_color="transparent")
        system_head.pack(fill="x", padx=8, pady=(5, 0))
        self.resources_title = GlassLabel(system_head, text="", height=16, font=small, text_color=SUBTEXT)
        self.resources_title.pack(side="left")
        for _key, name, color, _getter in reversed(_METRICS):
            GlassLabel(system_head, text=f"■ {name}", height=16, font=mono, text_color=color).pack(side="right", padx=(8, 0))
        self.system_chart = self._canvas(system_card, 120)
        self.system_chart.pack(fill="both", padx=6, pady=(2, 6))

        self.footer_label = GlassLabel(self, text="", height=18, anchor="w", font=mono, text_color=SUBTEXT)
        self.footer_label.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 6))

        for layer in (self, header, body, cards, middle):
            self._theme.add(layer, 0.47)
        for spark in self.sparklines.values():
            self._theme.add(spark, 0.84)
        for chart in (self.translation_chart, self.system_chart):
            self._theme.add(chart, 0.73)

    # ── controls ────────────────────────────────────────────────────────────
    def _restore_app_icon(self) -> None:
        if self.winfo_exists():
            self.iconbitmap(str(APP_ICON_PATH))

    def set_language(self, lang: str) -> None:
        self.lang = lang if lang in LABELS else "VI"
        texts = LABELS[self.lang]
        self.title(f"{APP_NAME} · {texts['title']}")
        self.title_label.configure(text=texts["title"])
        self.range_buttons.configure(values=list(texts["ranges"]))
        self.range_buttons.set(texts["ranges"][RANGES_S.index(self.range_s)])
        self.metric_titles["tps"].configure(text=texts["tps"])
        self.metric_titles["latency"].configure(text=texts["latency"])
        self.translations_title.configure(text=texts["translations"])
        self.legend_latency.configure(text=f"▮ {texts['legend_latency']}")
        self.legend_tps.configure(text=f"● {texts['legend_tps']}")
        self.recent_title.configure(text=texts["recent"])
        for cell, name in zip(self.recent_headers, texts["cols"]):
            cell.configure(text=name)
        self.resources_title.configure(text=texts["resources"])
        self._sync_pause_controls()
        self.refresh(force=True)

    def _select_range(self, value: str) -> None:
        ranges = LABELS[self.lang]["ranges"]
        if value in ranges:
            self.range_s = RANGES_S[ranges.index(value)]
            self.refresh(force=True)

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self._sync_pause_controls()
        if not self.paused:
            self.refresh()

    def _sync_pause_controls(self) -> None:
        texts = LABELS[self.lang]
        self.pause_button.configure(text=texts["resume" if self.paused else "pause"])
        self.live_label.configure(text=f"● {texts['paused' if self.paused else 'live']}",
                                  text_color=YELLOW if self.paused else GREEN)

    def close(self) -> None:
        if self._on_close is not None:
            self._on_close()
        if self.winfo_exists():
            self.destroy()

    # ── rendering ───────────────────────────────────────────────────────────
    def refresh(self, *, force: bool = False) -> None:
        if (self.paused and not force) or not self.winfo_exists():
            return
        texts = LABELS[self.lang]
        samples = self.history.system_since(self.range_s)
        snap = self.history.latest_system() or SystemSnapshot()
        for key, _name, _color, getter in _METRICS:
            percent = getter(snap)
            self.metric_values[key].configure(text=self._metric_text(key, snap), text_color=INK if percent is not None and percent < 70 else metric_color(percent))
            self._draw_sparkline(self.sparklines[key], [(s.at, getter(s.snapshot)) for s in samples], metric_color(percent))

        latest = self.history.latest_translation()
        summary = self.history.summary(self.range_s)
        tps = latest.tokens_per_second if latest else None
        lat = latest.latency_ms if latest else None
        self.metric_values["tps"].configure(text="—" if tps is None else f"{tps:.1f}", text_color=INK if tps else MUTED)
        self.metric_values["latency"].configure(text="—" if lat is None else format_latency(lat), text_color=latency_color(lat))
        self.metric_hints["tps"].configure(
            text=texts["none"] if summary.tps_avg is None else texts["avg"].format(value=f"{summary.tps_avg:.1f}"))
        self.metric_hints["latency"].configure(
            text=texts["none"] if summary.latency_p95 is None else texts["p95"].format(value=format_latency(summary.latency_p95)))

        now = self.history.clock()
        for cells, item in zip(self.recent_cells, self.history.recent_translations(self.RECENT_ROWS) + [None] * self.RECENT_ROWS):
            if item is None:
                for cell in cells:
                    cell.configure(text="")
                continue
            cells[0].configure(text=f"-{max(0, round(now - item.at))}s", text_color=MUTED)
            cells[1].configure(text=item.source, text_color=TEXT)
            cells[2].configure(text="—" if item.tokens_per_second is None else f"{item.tokens_per_second:.1f}", text_color=BLUE)
            cells[3].configure(text=format_latency(item.latency_ms), text_color=latency_color(item.latency_ms))

        self._draw_translations(self.history.translations_since(self.range_s))
        self._draw_system(samples)
        footer = [texts["count"].format(count=summary.count), texts["sampling"]]
        if snap.gpu_percent is None and samples:
            footer.insert(1, texts["no_gpu"])
        self.footer_label.configure(text="   ·   ".join(footer))

    @staticmethod
    def _metric_text(key: str, snap: SystemSnapshot) -> str:
        if key == "cpu":
            return "—" if snap.cpu_percent is None else f"{snap.cpu_percent:.0f}%"
        if key == "gpu":
            return "—" if snap.gpu_percent is None else f"{snap.gpu_percent:.0f}%"
        used, total = (snap.vram_used_gb, snap.vram_total_gb) if key == "vram" else (snap.ram_used_gb, snap.ram_total_gb)
        if used is None or total is None:
            return "—"
        return f"{used:.1f}/{total:.0f}G"

    def _x(self, at: float, left: float, width: float) -> float:
        return left + width * (1.0 - (self.history.clock() - at) / self.range_s)

    @staticmethod
    def _size(canvas: tk.Canvas) -> tuple[int, int]:
        return max(canvas.winfo_width(), 1), max(canvas.winfo_height(), int(canvas.cget("height")))

    def _line(self, canvas, points, left, top, width, height, maximum, color, *, fill=False):
        coords = []
        for at, value in points:
            if value is None:
                continue
            coords.extend((self._x(at, left, width), top + height * (1.0 - min(value, maximum) / maximum)))
        if len(coords) < 4:
            return
        if fill:
            bottom = top + height
            canvas.create_polygon(coords[0], bottom, *coords, coords[-2], bottom, fill=_blend(color), outline="")
        canvas.create_line(*coords, fill=color, width=1.5)

    def _draw_sparkline(self, canvas: tk.Canvas, points, color: str) -> None:
        canvas.delete("!wallpaper")
        width, height = self._size(canvas)
        self._line(canvas, points, 0, 1, width, height - 2, 100.0, color, fill=True)

    def _time_axis(self, canvas, left, width, y) -> None:
        marks = {60: (60, 45, 30, 15, 0), 300: (300, 240, 180, 120, 60, 0), 900: (900, 600, 300, 0)}[self.range_s]
        for seconds in marks:
            x = left + width * (1.0 - seconds / self.range_s)
            label = LABELS[self.lang]["now"] if seconds == 0 else (f"-{seconds // 60}m" if seconds >= 60 else f"-{seconds}s")
            canvas.create_text(x, y, text=label, fill=FAINT, font=("Consolas", 8),
                               anchor="e" if seconds == 0 else ("w" if seconds == self.range_s else "center"))

    def _grid(self, canvas, left, top, width, height, rows, label, *, right_label=None):
        for i in range(rows + 1):
            y = top + height - height * i / rows
            canvas.create_line(left, y, left + width, y, fill=GRID)
            canvas.create_text(left - 4, y, text=label(i / rows), fill=FAINT, font=("Consolas", 8), anchor="e")
            if right_label is not None:
                canvas.create_text(left + width + 4, y, text=right_label(i / rows), fill=FAINT, font=("Consolas", 8), anchor="w")

    def _draw_translations(self, items) -> None:
        canvas = self.translation_chart
        canvas.delete("!wallpaper")
        width, height = self._size(canvas)
        left, top, right_pad = 40, 6, 26
        chart_w, chart_h = width - left - right_pad, height - top - 16
        latencies = [s.latency_ms for s in items if s.latency_ms is not None]
        max_lat = max([2500.0, *latencies])
        max_tps = max([60.0, *(s.tokens_per_second for s in items if s.tokens_per_second is not None)])
        self._grid(canvas, left, top, chart_w, chart_h, 4, lambda f: format_latency(f * max_lat) if f else "0",
                   right_label=lambda f: f"{f * max_tps:.0f}")
        bar_w = max(2.0, min(8.0, chart_w / self.range_s * 0.8))
        for item in items:
            if item.latency_ms is None:
                continue
            x = self._x(item.at, left, chart_w)
            bar_h = chart_h * item.latency_ms / max_lat
            canvas.create_rectangle(x - bar_w / 2, top + chart_h - bar_h, x + bar_w / 2, top + chart_h,
                                    fill=METRICS["latency"] if item.latency_ms < 800 else latency_color(item.latency_ms), outline="")
        tps_points = [(s.at, s.tokens_per_second) for s in items]
        self._line(canvas, tps_points, left, top, chart_w, chart_h, max_tps, METRICS["tps"])
        for at, value in tps_points:
            if value is not None:
                x, y = self._x(at, left, chart_w), top + chart_h * (1.0 - value / max_tps)
                canvas.create_oval(x - 2.5, y - 2.5, x + 2.5, y + 2.5, fill=METRICS["tps"], outline="")
        self._time_axis(canvas, left, chart_w, height - 6)
        if not items:
            canvas.create_text(left + chart_w / 2, top + chart_h / 2, text=LABELS[self.lang]["empty"],
                               fill=MUTED, font=("Segoe UI", 10))

    def _draw_system(self, samples) -> None:
        canvas = self.system_chart
        canvas.delete("!wallpaper")
        width, height = self._size(canvas)
        left, top = 40, 6
        chart_w, chart_h = width - left - 8, height - top - 16
        self._grid(canvas, left, top, chart_w, chart_h, 4, lambda f: f"{f * 100:.0f}%")
        for threshold, color in ((70.0, YELLOW), (85.0, RED)):
            y = top + chart_h * (1.0 - threshold / 100.0)
            canvas.create_line(left, y, left + chart_w, y, fill=_blend(color, amount=0.45), dash=(3, 4))
        for _key, _name, color, getter in _METRICS:
            self._line(canvas, [(s.at, getter(s.snapshot)) for s in samples], left, top, chart_w, chart_h, 100.0, color)
        self._time_axis(canvas, left, chart_w, height - 6)
