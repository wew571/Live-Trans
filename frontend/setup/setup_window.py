"""Run the preflight and installer before loading application dependencies."""

import errno
import logging
import math
import tkinter as tk
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from threading import Event
from time import monotonic
from tkinter import ttk

from core.config import APP_ICON_PATH, APP_NAME
from core.settings.ocr_settings import FLOW_DIRECT, OCR_SIZES, PRESETS, ocr_model_key
from core.translation.qwen_assets import DEFAULT_QWEN_QUANT
from core.setup.setup_libraries import distributions_snapshot
from core.setup.setup_models import (
    NLLB_CUSTOM_MODEL_KEY, QWEN_RUNTIME_KEY, QwenModelItem, model_readiness_snapshot, qwen_mmproj_key,
)
from core.setup.setup_types import DownloadCertificateError, DownloadInterrupted, InstallationItem
from frontend.windows_shell import set_process_app_id


_BACKOFF_SECONDS = (2, 4, 8, 16, 30)
_BG = "#11111b"
_PANEL = "#181825"
_FG = "#cdd6f4"
_MUTED = "#a6adc8"
_BLUE = "#89b4fa"
_LOG_MAX_LINES = 1000
_ADDON_GROUPS = (
    ("Nhận dạng chữ (OCR)", {
        ocr_model_key(role, size): f"PP-OCRv6 {size.title()} · {label}"
        for size in OCR_SIZES
        for role, label in (("det", "Phát hiện"), ("rec", "Nhận dạng"))
    }),
    ("Mô hình dịch NLLB", {
        NLLB_CUSTOM_MODEL_KEY: "Nhật → Việt (NLLB Custom ONNX)",
        "translate-ja-en-nllb": "Nhật → Anh (NLLB-200 Distilled 600M)",
    }),
    ("Bộ chạy Qwen", {QWEN_RUNTIME_KEY: "llama.cpp Vulkan"}),
    ("Qwen Vision (Vulkan)", {
        qwen_mmproj_key(preset.qwen_model): f"{name} · {preset.qwen_model.upper()} (mmproj)"
        for name, preset in PRESETS.items() if preset.flow == FLOW_DIRECT
    }),
)
_ADDON_GROUPS_EN = (
    ("Text recognition (OCR)", {
        ocr_model_key(role, size): f"PP-OCRv6 {size.title()} · {label}"
        for size in OCR_SIZES
        for role, label in (("det", "Detection"), ("rec", "Recognition"))
    }),
    ("NLLB translation models", {
        NLLB_CUSTOM_MODEL_KEY: "Japanese → Vietnamese (NLLB Custom ONNX)",
        "translate-ja-en-nllb": "Japanese → English (NLLB-200 Distilled 600M)",
    }),
    ("Qwen Runtimes", {QWEN_RUNTIME_KEY: "llama.cpp Vulkan"}),
    ("Qwen Vision (Vulkan)", {
        qwen_mmproj_key(preset.qwen_model): f"{name} · {preset.qwen_model.upper()} (mmproj)"
        for name, preset in PRESETS.items() if preset.flow == FLOW_DIRECT
    }),
)


@dataclass
class _ScanResult:
    missing: tuple[InstallationItem, ...]
    errors: dict[str, Exception]


class _PauseDownload(Exception):
    pass


def _scan(items: Sequence[InstallationItem], report=None, *, english: bool = False) -> _ScanResult:
    missing = []
    errors = {}
    with model_readiness_snapshot(), distributions_snapshot():
        for index, item in enumerate(items):
            if report is not None:
                text = f"Checking {item.label}…" if english else f"Đang kiểm tra {item.label}…"
                report(text, index * 100 // len(items))
            try:
                if not item.is_ready():
                    missing.append(item)
            except Exception as exc:
                missing.append(item)
                errors[item.key] = exc
    if report is not None:
        report("Check complete." if english else "Đã kiểm tra xong.", 100)
    return _ScanResult(tuple(missing), errors)


def _configure_styles(root: tk.Tk) -> None:
    root.configure(background=_BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TFrame", background=_BG)
    style.configure("Panel.TFrame", background=_PANEL)
    style.configure("TLabel", background=_BG, foreground=_FG, font=("Segoe UI", 10))
    style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"))
    style.configure("Status.TLabel", foreground=_MUTED, font=("Segoe UI", 9))
    style.configure("Error.TLabel", foreground="#f38ba8", font=("Segoe UI", 9))
    style.configure("Panel.TLabel", background=_PANEL)
    style.configure("Group.TLabel", background=_PANEL, font=("Segoe UI", 12, "bold"))
    style.configure("AddonGroup.TLabel", background=_PANEL, font=("Segoe UI", 10, "bold"))
    style.configure("AddonStatus.TLabel", background=_PANEL, foreground=_MUTED, font=("Segoe UI", 9))
    style.configure("AddonReady.TLabel", background=_PANEL, foreground="#a6e3a1", font=("Segoe UI", 9))
    style.configure("Addon.TCheckbutton", padding=(3, 1))
    style.configure("Addon.TCombobox", background="#313244", bordercolor="#45475a",
                    fieldbackground="#313244", arrowcolor=_FG, foreground=_FG)
    style.map("Addon.TCombobox", fieldbackground=[("readonly", "#313244"), ("disabled", _PANEL)],
              foreground=[("disabled", _MUTED)], selectbackground=[("readonly", "#313244")],
              selectforeground=[("readonly", _FG)])
    root.option_add("*TCombobox*Listbox.background", "#313244")
    root.option_add("*TCombobox*Listbox.foreground", _FG)
    root.option_add("*TCombobox*Listbox.selectBackground", _BLUE)
    root.option_add("*TCombobox*Listbox.selectForeground", _BG)
    style.configure("TCheckbutton", background=_PANEL, foreground=_FG,
                    indicatorbackground="#313244", padding=(3, 4), font=("Segoe UI", 10))
    style.map("TCheckbutton", background=[("active", "#313244")],
              foreground=[("disabled", _MUTED)],
              indicatorbackground=[("selected", _BLUE)])
    style.configure("TButton", background="#313244", foreground=_FG,
                    padding=(9, 6), bordercolor="#45475a", font=("Segoe UI", 9))
    style.map("TButton", background=[("active", "#45475a")], foreground=[("disabled", _MUTED)])
    style.configure("Install.TButton", background=_BLUE, foreground=_BG)
    style.map("Install.TButton", background=[("disabled", "#313244"), ("active", "#b4befe")],
              foreground=[("disabled", _MUTED)])
    style.configure("Horizontal.TProgressbar", background=_BLUE, troughcolor="#313244",
                    bordercolor="#313244", lightcolor=_BLUE, darkcolor=_BLUE, thickness=9)
    style.configure("Vertical.TScrollbar", background="#45475a", troughcolor=_PANEL,
                    arrowcolor=_FG, bordercolor=_PANEL, lightcolor="#45475a", darkcolor="#45475a")


class _Checklist:
    def __init__(self, parent, column, title, action, install, *, fit_rows=False, english=False):
        self.fit_rows = fit_rows
        self.english = english
        self.frame = ttk.Frame(parent, style="Panel.TFrame", padding=12)
        padding = (0, 6) if column == 0 else (6, 0)
        self.frame.grid(row=0, column=column, sticky="nsew", padx=padding)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(1, weight=1)
        ttk.Label(self.frame, text=title, style="Group.TLabel").grid(row=0, column=0, sticky="w")
        self.select_all = ttk.Button(
            self.frame, text="Select all" if english else "Chọn tất cả", command=self._toggle_all,
        )
        self.select_all.grid(row=0, column=1, sticky="e", columnspan=2)

        self.canvas = tk.Canvas(self.frame, background=_PANEL, highlightthickness=0, width=275, height=170)
        self.canvas.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(8, 10))
        if not fit_rows:
            scrollbar = ttk.Scrollbar(self.frame, orient="vertical", command=self.canvas.yview)
            scrollbar.grid(row=1, column=2, sticky="ns", pady=(8, 10))
            self.canvas.configure(yscrollcommand=scrollbar.set)
        self.rows = ttk.Frame(self.canvas, style="Panel.TFrame")
        window_id = self.canvas.create_window((0, 0), window=self.rows, anchor="nw")
        self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(window_id, width=event.width))
        self.rows.bind("<Configure>", self._measure_rows)
        if not fit_rows:
            self.canvas.bind("<MouseWheel>", self._scroll)
            self.rows.bind("<MouseWheel>", self._scroll)

        self.install = ttk.Button(self.frame, text=action, style="Install.TButton",
                                  command=lambda: install(self.selected()))
        self.install.grid(row=2, column=0, columnspan=3, sticky="ew")
        self.entries = {}
        self.enabled = False

    def update(self, items, *, columns=1):
        selected = {item.key for item in self.selected()}
        for widget in self.rows.winfo_children():
            widget.destroy()
        self.entries.clear()
        for column in range(2):
            active = column < columns
            self.rows.columnconfigure(column, weight=int(active), uniform="checklist" if active else "")
        for index, item in enumerate(items):
            variable = tk.BooleanVar(self.rows, value=item.key in selected)
            box = ttk.Checkbutton(self.rows, text=item.label, variable=variable, command=self._sync_buttons)
            row, column = divmod(index, columns)
            box.grid(row=row, column=column, sticky="ew", padx=(0, 8) if columns > 1 and column == 0 else 0)
            if not self.fit_rows:
                box.bind("<MouseWheel>", self._scroll)
                box.bind("<FocusIn>", lambda event: self._show_focused(event.widget))
            self.entries[item.key] = (item, variable, box)
        if not self.entries:
            ttk.Label(
                self.rows, text="All installed" if self.english else "Đã đầy đủ", style="Panel.TLabel",
            ).grid(sticky="w", pady=5)
        self._sync_buttons()

    def _measure_rows(self, event):
        self.canvas.configure(scrollregion=(0, 0, event.width, event.height))
        if self.fit_rows:
            self.canvas.configure(height=event.height)

    def selected(self):
        return [item for item, variable, _ in self.entries.values() if variable.get()]

    def set_enabled(self, enabled):
        self.enabled = enabled
        for _, _, box in self.entries.values():
            box.state(["!disabled" if enabled else "disabled"])
        self._sync_buttons()

    def _sync_buttons(self):
        selected = self.selected()
        all_selected = bool(self.entries) and len(selected) == len(self.entries)
        if self.english:
            caption = "Deselect all" if all_selected else "Select all"
        else:
            caption = "Bỏ chọn tất cả" if all_selected else "Chọn tất cả"
        self.select_all.configure(text=caption)
        self.select_all.state(["!disabled" if self.enabled and self.entries else "disabled"])
        self.install.state(["!disabled" if self.enabled and selected else "disabled"])

    def _toggle_all(self):
        value = len(self.selected()) != len(self.entries)
        for _, variable, _ in self.entries.values():
            variable.set(value)
        self._sync_buttons()

    def _scroll(self, event):
        self.canvas.yview_scroll(-int(event.delta / 120), "units")
        return "break"

    def _show_focused(self, box):
        visible_top = self.canvas.canvasy(0)
        visible_height = self.canvas.winfo_height()
        top = box.winfo_y()
        bottom = top + box.winfo_height()
        content_height = self.rows.winfo_height()
        if top < visible_top:
            self.canvas.yview_moveto(top / content_height)
        elif bottom > visible_top + visible_height:
            self.canvas.yview_moveto((bottom - visible_height) / content_height)


class _AddonChoice:
    def __init__(self, parent, row, label, items, on_change, *, english=False):
        self.items = items
        self.english = english
        self.checked = tk.BooleanVar(parent)
        self.box = ttk.Checkbutton(parent, text=label, variable=self.checked, command=on_change,
                                   style="Addon.TCheckbutton")
        self.box.grid(row=row, column=0, sticky="w")
        self.status = ttk.Label(parent, style="AddonStatus.TLabel")
        self.status.grid(row=row, column=2, sticky="e", padx=(8, 0))
        self.quant = None
        if len(items) > 1:
            current = next((item.quant for item in items.values() if not item.optional), DEFAULT_QWEN_QUANT)
            self.quant = ttk.Combobox(
                parent, width=11, values=tuple(items), state="readonly", style="Addon.TCombobox",
            )
            self.quant.set(current if current in items else next(iter(items)))
            self.quant.grid(row=row, column=1, sticky="e", padx=(4, 0))
            def change_quant(_event):
                self.checked.set(False)
                on_change()

            self.quant.bind("<<ComboboxSelected>>", change_quant)

    @property
    def item(self):
        if self.quant is None:
            return next(iter(self.items.values()))
        return self.items[self.quant.get()]

    def update(self, missing, errors, enabled):
        item = self.item
        if item.key in errors:
            status = "Check error" if self.english else "Lỗi kiểm tra"
        elif item.key not in missing:
            status = "Installed" if self.english else "Đã cài"
        elif not item.optional:
            status = "Required" if self.english else "Bắt buộc"
        else:
            status = "Missing" if self.english else "Chưa cài"
        if isinstance(item, QwenModelItem):
            status += f" · {item.download_size / 1_000_000_000:.2f} GB"
        style = "AddonReady.TLabel" if item.key not in missing else "AddonStatus.TLabel"
        self.status.configure(text=status, style=style)
        selectable = self.selectable(missing)
        if not selectable:
            self.checked.set(False)
        self.box.state(["!disabled" if enabled and selectable else "disabled"])
        if self.quant is not None:
            self.quant.configure(state="readonly" if enabled else "disabled")

    def selectable(self, missing):
        return self.item.optional and self.item.key in missing


class _AddonPanel:
    def __init__(self, parent, items, install, *, english=False):
        self.english = english
        self.frame = ttk.Frame(parent, style="Panel.TFrame", padding=12)
        self.frame.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(10, 0))
        self.frame.columnconfigure((0, 1), weight=1)
        ttk.Label(
            self.frame, text="Additional models" if english else "Mô hình bổ sung", style="Group.TLabel",
        ).grid(row=0, column=0, sticky="w")
        self.choices = []
        self.missing = set()
        self.errors = {}
        self.enabled = False
        model_items = {item.key: item for item in items if item.category == "model"}
        self.available = any(item.optional for item in model_items.values())

        qwen = ttk.Frame(self.frame, style="Panel.TFrame")
        qwen.grid(row=1, column=0, sticky="nsew", padx=(0, 16), pady=(8, 4))
        qwen.columnconfigure(0, weight=1)
        variants = {
            preset.qwen_model: name for name, preset in PRESETS.items() if preset.flow == FLOW_DIRECT
        }
        model_row = 0
        for variant, name in variants.items():
            choices = {
                item.quant: item for item in model_items.values()
                if isinstance(item, QwenModelItem) and item.variant == variant
            }
            if choices:
                first_item = next(iter(choices.values()))
                model_name = first_item.label.removesuffix(f" {first_item.quant}")
                self.choices.append(_AddonChoice(qwen, model_row, name, choices, self._sync, english=english))
                ttk.Label(qwen, text=model_name, style="AddonStatus.TLabel").grid(
                    row=model_row + 1, column=0, sticky="w", padx=(22, 0), pady=(0, 10),
                )
                model_row += 2

        groups = ttk.Frame(self.frame, style="Panel.TFrame")
        groups.grid(row=1, column=1 if self.choices else 0, sticky="nsew", pady=(8, 4))
        groups.columnconfigure(0, weight=1)
        group_row = 0
        addon_groups = _ADDON_GROUPS_EN if english else _ADDON_GROUPS
        for title, labels in addon_groups:
            available = {key: label for key, label in labels.items() if key in model_items}
            if available:
                ttk.Label(groups, text=title, style="AddonGroup.TLabel").grid(
                    row=group_row, column=0, sticky="w", pady=(4 if group_row else 0, 0),
                )
                group_row += 1
                for key, label in available.items():
                    self.choices.append(
                        _AddonChoice(groups, group_row, label, {"": model_items.pop(key)}, self._sync, english=english)
                    )
                    group_row += 1
        other = [item for item in model_items.values() if item.optional and not isinstance(item, QwenModelItem)]
        if other and group_row:
            ttk.Label(
                groups, text="Other translation models" if english else "Mô hình dịch khác", style="AddonGroup.TLabel",
            ).grid(
                row=group_row, column=0, sticky="w", pady=(4, 0),
            )
            group_row += 1
        for item in other:
            self.choices.append(_AddonChoice(groups, group_row, item.label, {"": item}, self._sync, english=english))
            group_row += 1

        self.install = ttk.Button(
            self.frame, text="Install selected" if english else "Cài lựa chọn", style="Install.TButton",
            command=lambda: install(self.selected()),
        )
        self.install.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self._sync()

    def selected(self):
        return [choice.item for choice in self.choices if choice.checked.get() and choice.selectable(self.missing)]

    def update(self, result):
        self.missing = {item.key for item in result.missing}
        self.errors = result.errors
        self._sync()

    def set_enabled(self, enabled):
        self.enabled = enabled
        self._sync()

    def _sync(self):
        for choice in self.choices:
            choice.update(self.missing, self.errors, self.enabled)
        self.install.state(["!disabled" if self.enabled and self.selected() else "disabled"])


class _SetupWindow:
    def __init__(self, root, items: Sequence[InstallationItem], executor: ThreadPoolExecutor,
                 finish, *, install_now=False, offer_optional=False, batch_progress=False, allow_pause=False,
                 lang="VI"):
        self.root = root
        self.items = tuple(items)
        self.executor = executor
        self.finish = finish
        self.english = lang.upper().startswith("EN")
        self.install_now = install_now
        self.can_continue = False
        self.offer_optional = offer_optional
        self.review_optional = offer_optional
        self.messages = SimpleQueue()
        self.log_lines = SimpleQueue()
        self.job: Future | None = None
        self.on_done: Callable | None = None
        self.pending: list[InstallationItem] = []
        self.ready = False
        self.closing = False
        self.retry_index = 0
        self.retry_time: float | None = None
        self.percent: int | None = 0
        self.animating = False
        self.pause_requested = Event()

        tr = self._text
        title = tr(f"Thiết lập {APP_NAME}", f"{APP_NAME} Setup")
        root.title(title)
        root.minsize(670, 430)
        _configure_styles(root)
        if APP_ICON_PATH.is_file():
            try:
                root.iconbitmap(str(APP_ICON_PATH))
            except tk.TclError:
                pass
        root.protocol("WM_DELETE_WINDOW", self._close)

        frame = ttk.Frame(root, padding=20)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=title, style="Title.TLabel").pack(anchor="w")

        progress_row = ttk.Frame(frame)
        progress_row.pack(fill="x", pady=(12, 0))
        self.progress = ttk.Progressbar(progress_row, maximum=100)
        self.progress.pack(side="left", fill="x", expand=True)
        self.progress_text = ttk.Label(progress_row, text="0%", width=6, anchor="e", style="Status.TLabel")
        self.progress_text.pack(side="right")
        self.status = ttk.Label(frame, text=tr("Đang kiểm tra…", "Checking…"), style="Status.TLabel", wraplength=610)
        self.status.pack(anchor="w", pady=(5, 0))
        self.batch_status = None
        if batch_progress:
            self.batch_status = ttk.Label(frame, style="Status.TLabel")
            self.batch_status.pack(anchor="w", pady=(4, 0))

        self.group_view = ttk.Frame(frame)
        self.group_view.columnconfigure(0, weight=1)
        self.group_view.rowconfigure(0, weight=1)
        self.group_canvas = tk.Canvas(self.group_view, background=_BG, highlightthickness=0, width=1, height=1)
        self.group_canvas.grid(row=0, column=0, sticky="nsew")
        group_scrollbar = ttk.Scrollbar(self.group_view, orient="vertical", command=self.group_canvas.yview)
        group_scrollbar.grid(row=0, column=1, sticky="ns")
        def update_group_scrollbar(first, last):
            group_scrollbar.set(first, last)
            if float(first) == 0 and float(last) == 1:
                group_scrollbar.grid_remove()
            else:
                group_scrollbar.grid()

        self.group_canvas.configure(yscrollcommand=update_group_scrollbar)
        self.groups = ttk.Frame(self.group_canvas)
        group_id = self.group_canvas.create_window((0, 0), window=self.groups, anchor="nw")
        self.group_canvas.bind("<Configure>", lambda event: self.group_canvas.itemconfigure(group_id, width=event.width))
        self.groups.bind("<Configure>", self._measure_groups)
        self.root.bind("<MouseWheel>", self._scroll_groups, add="+")
        self.root.bind("<FocusIn>", self._show_group_focus, add="+")
        self.groups.columnconfigure((0, 1), weight=1, uniform="setup-groups")
        self.groups.rowconfigure(0, weight=1)
        self.libraries = _Checklist(
            self.groups, 0, tr("Thư viện Python", "Python packages"),
            tr("Cài thư viện đã chọn", "Install selected packages"), self._install,
            fit_rows=True, english=self.english,
        )
        self.models = _Checklist(
            self.groups, 1, tr("Mô hình bắt buộc", "Required models"),
            tr("Cài mô hình đã chọn", "Install selected models"), self._install,
            english=self.english,
        )
        if install_now:
            self.libraries.frame.grid_remove()
            self.models.frame.grid_configure(column=0, columnspan=2, padx=0)
        self.optional = _AddonPanel(self.groups, self.items, self._install, english=self.english)
        self.optional.frame.grid_remove()

        self.log_panel = ttk.Frame(frame, style="Panel.TFrame", padding=10)
        self.log_panel.columnconfigure(0, weight=1)
        ttk.Label(
            self.log_panel, text=tr("Nhật ký cài thư viện", "Package installation log"), style="Group.TLabel",
        ).grid(
            row=0, column=0, sticky="w", pady=(0, 6),
        )
        self.terminal = tk.Text(
            self.log_panel, width=1, height=8, wrap="char", state="disabled", takefocus=True,
            background=_BG, foreground=_FG, selectbackground="#45475a", selectforeground=_FG,
            font=("Consolas", 9), relief="flat", borderwidth=0, highlightthickness=0, padx=8, pady=6,
        )
        self.terminal.grid(row=1, column=0, sticky="ew")
        scrollbar = ttk.Scrollbar(self.log_panel, orient="vertical", command=self.terminal.yview)
        scrollbar.grid(row=1, column=1, sticky="ns")
        self.terminal.configure(yscrollcommand=scrollbar.set)

        self.details = ttk.Label(frame, style="Error.TLabel", wraplength=610)
        self.details.pack(anchor="w", pady=(10, 0))
        self.retry = ttk.Button(frame, text=tr("Thử lại", "Retry"))
        self.pause_button = ttk.Button(frame, text=tr("Tạm dừng", "Pause"), command=self._close) if allow_pause else None
        self.continue_button = ttk.Button(frame, text=tr("Tiếp tục", "Continue"), command=self._complete, style="Install.TButton")

        self.scan_timer = root.after_idle(self._start_scan)
        self.poll_timer = root.after(25, self._poll)

    def _text(self, vi, en):
        return en if self.english else vi

    def stop_timers(self):
        self.root.after_cancel(self.scan_timer)
        self.root.after_cancel(self.poll_timer)
        self.progress.stop()

    def _start_scan(self):
        if self.closing:
            return
        self.retry.pack_forget()
        self.details.configure(text="")
        self._set_status(self._text("Đang kiểm tra…", "Checking…"), 0)
        self._set_enabled(False)
        self._submit(lambda: _scan(self.items, self._report, english=self.english), self._finish_scan)

    def _finish_scan(self, result):
        required = [item for item in result.missing if not item.optional]
        self.offer_optional = self.offer_optional or bool(required)
        if not self.offer_optional or (not result.missing and not self.review_optional):
            self._complete()
            return
        self._display_missing(result)
        if result.errors:
            item = next(item for item in result.missing if item.key in result.errors)
            self._show_failure(item, result.errors[item.key], checking=True)
        elif self.install_now:
            self.install_now = False
            self._install(required)
        else:
            if required:
                status = self._text("Chọn các mục còn thiếu để cài đặt.", "Select missing items to install.")
            else:
                status = self._text(
                    "Đã đủ mục bắt buộc. Bạn có thể cài thêm mô hình hoặc tiếp tục.",
                    "All required items are ready. You can install additional models or continue.",
                )
            self._set_status(status, 100)
            self._set_enabled(True)

    def _install(self, selected):
        if not selected or self.job is not None or self.retry_time is not None or self.closing:
            return
        self.pending = list(selected)
        self.retry_index = 0
        self._start_attempt(resuming=False)

    def _start_attempt(self, *, resuming):
        self.retry_time = None
        self.retry.pack_forget()
        self.details.configure(text="")
        self._set_enabled(False)
        item = self.pending[0]
        if item.category == "library":
            action = self._text("Đang cài thư viện", "Installing package")
        else:
            action = self._text("Đang tải mô hình", "Downloading model")
        activity = f"{action} {item.label}…"
        initial_percent = self.percent if resuming else None
        self._set_status(activity, initial_percent)
        if self.pause_button is not None and item.category == "model":
            self.pause_button.pack(anchor="w", pady=(8, 0))
        if item.category == "library":
            if not self.log_panel.winfo_manager():
                self.log_panel.pack(before=self.details, fill="x", pady=(12, 0))
                self.root.minsize(670, 560)
            self._append_log([f"\n{activity}"])

        def attempt():
            last_percent = initial_percent

            def progress(completed, total):
                nonlocal last_percent
                if self.pause_requested.is_set():
                    raise _PauseDownload()
                if item.category != "model":
                    return
                percent = max(0, min(100, completed * 100 // total)) if total and total > 0 else None
                if percent != last_percent:
                    last_percent = percent
                    self._report(activity, percent)

            error = None
            try:
                if item.install_with_log is None:
                    item.install(progress)
                else:
                    item.install_with_log(progress, self.log_lines.put)
            except _PauseDownload:
                return None
            except Exception as exc:
                error = exc
            return _scan(self.items, english=self.english), error

        self._submit(attempt, self._finish_attempt)

    def _finish_attempt(self, outcome):
        if self.pause_button is not None:
            self.pause_button.pack_forget()
        result, error = outcome
        item = self.pending[0]
        missing_keys = {entry.key for entry in result.missing}
        self.pending = [entry for entry in self.pending if entry.key in missing_keys]
        self._display_missing(result)
        if item.key in missing_keys and isinstance(error, DownloadInterrupted):
            if item.category == "library":
                self._append_log([self._text(
                    "Kết nối bị gián đoạn. Đang chờ thử lại…",
                    "Connection interrupted. Waiting to retry…",
                )])
            self._pause_for_retry(item)
            return
        if error is None and item.key in missing_keys:
            error = result.errors.get(item.key) or RuntimeError(self._text(
                "Mục này vẫn còn thiếu sau khi cài đặt.",
                "This item is still missing after installation.",
            ))
        if item.category == "library":
            if error is not None:
                action = self._text("Không thể cài đặt", "Could not install")
            else:
                action = self._text("Đã cài đặt", "Installed")
            self._append_log([f"{action} {item.label}."])
        if error is not None:
            self._show_failure(item, error)
        elif self.pending:
            self.retry_index = 0
            self._start_attempt(resuming=False)
        else:
            self._start_scan()

    def _pause_for_retry(self, item):
        delay = _BACKOFF_SECONDS[min(self.retry_index, len(_BACKOFF_SECONDS) - 1)]
        self.retry_index += 1
        self.retry_time = monotonic() + delay
        self._set_progress(self.percent, animate=False)
        self._update_countdown(item, delay)
        self._show_retry(self._text("Thử ngay", "Try now"), lambda: self._start_attempt(resuming=True))

    def _update_countdown(self, item, seconds):
        self.status.configure(text=self._text(
            f"Kết nối bị gián đoạn khi tải {item.label}. Thử lại sau {seconds} giây…",
            f"Connection interrupted while downloading {item.label}. Retrying in {seconds}s…",
        ))

    def _show_failure(self, item, error, *, checking=False):
        tr = self._text
        if self.english:
            status_text = f"Could not {'check' if checking else 'install'} {item.label}."
        else:
            status_text = f"Không thể {'kiểm tra' if checking else 'cài đặt'} {item.label}."
        self._set_status(status_text, self.percent, animate=False)
        if isinstance(error, DownloadCertificateError):
            hint = tr(
                "Không thể xác minh chứng chỉ HTTPS. Kiểm tra ngày giờ, chứng chỉ hệ thống và mục certifi trong Thư viện Python.",
                "Could not verify the HTTPS certificate. Check your system clock, root certificates, and certifi in Python packages.",
            )
        elif isinstance(error, PermissionError):
            hint = tr("Kiểm tra quyền truy cập thư mục cài đặt.", "Check permissions for the installation folder.")
        elif isinstance(error, OSError) and error.errno == errno.ENOSPC:
            hint = tr("Giải phóng dung lượng ổ đĩa rồi thử lại.", "Free up disk space and try again.")
        elif checking:
            hint = tr(
                "Kiểm tra đường dẫn và quyền truy cập rồi kiểm tra lại.",
                "Check the path and permissions, then check again.",
            )
        elif item.category == "library":
            hint = tr(
                "Kiểm tra môi trường Python, kết nối mạng và quyền ghi rồi thử lại.",
                "Check your Python environment, network connection, and write permissions, then try again.",
            )
        else:
            hint = tr(
                "Kiểm tra kết nối mạng và dung lượng ổ đĩa rồi thử lại.",
                "Check your network connection and disk space, then try again.",
            )
        detail = str(error).strip() or type(error).__name__
        if len(detail) > 360:
            detail = "…" + detail[-360:]
        self.details.configure(text=f"{hint}\n{detail}")
        self._set_enabled(True)
        if not checking and self.pending:
            self._show_retry(tr("Thử lại", "Retry"), lambda: self._install(self.pending))
        else:
            self._show_retry(tr("Kiểm tra lại", "Check again"), self._start_scan)

    def _display_missing(self, result):
        if self.batch_status is not None:
            total = len(self.items)
            ready_count = total - len(result.missing)
            self.batch_status.configure(text=self._text(
                f"Đã sẵn sàng: {ready_count}/{total} mục",
                f"Ready: {ready_count}/{total} items",
            ))
        self.can_continue = all(item.optional for item in result.missing)
        libraries = [item for item in result.missing if item.category == "library"]
        models = [item for item in result.missing if item.category == "model" and not item.optional]
        self.libraries.update(libraries, columns=2 if not models else 1)
        self.models.update(models)
        show_libraries = bool(libraries) and not self.install_now
        if show_libraries:
            self.libraries.frame.grid(column=0, columnspan=1 if models else 2, padx=(0, 6) if models else 0)
        else:
            self.libraries.frame.grid_remove()
        if models or self.install_now:
            self.models.frame.grid(column=1 if show_libraries else 0, columnspan=1 if show_libraries else 2,
                                   padx=(6, 0) if show_libraries else 0)
        else:
            self.models.frame.grid_remove()
        self.optional.update(result)
        if self.optional.available and self.offer_optional:
            self.optional.frame.grid()
            self.models.canvas.configure(height=min(170, max(1, len(models)) * 27))
            self.root.minsize(840, 620)
        else:
            self.optional.frame.grid_remove()
        if self.can_continue and self.offer_optional:
            self.continue_button.pack(anchor="e", pady=(10, 0))
        else:
            self.continue_button.pack_forget()
        if (result.missing or self.review_optional) and not self.group_view.winfo_manager():
            self.group_view.pack(before=self.details, fill="both", expand=True, pady=(16, 0))

    def _measure_groups(self, event):
        self.group_canvas.configure(
            scrollregion=(0, 0, event.width, event.height),
            height=min(event.height, max(340, self.root.winfo_screenheight() - 270)),
        )

    def _scroll_groups(self, event):
        if str(event.widget).startswith(f"{self.groups}.") or event.widget is self.group_canvas:
            self.group_canvas.yview_scroll(-int(event.delta / 120), "units")

    def _show_group_focus(self, event):
        if not str(event.widget).startswith(f"{self.groups}."):
            return
        top = event.widget.winfo_rooty() - self.groups.winfo_rooty()
        bottom = top + event.widget.winfo_height()
        visible_height = self.group_canvas.winfo_height()
        visible_top = self.group_canvas.canvasy(0)
        content_height = self.groups.winfo_height()
        if top < visible_top:
            self.group_canvas.yview_moveto(top / content_height)
        elif bottom > visible_top + visible_height:
            self.group_canvas.yview_moveto((bottom - visible_height) / content_height)

    def _show_retry(self, label, command):
        self.retry.configure(text=label, command=command)
        self.retry.pack(anchor="w", pady=(8, 0))

    def _set_enabled(self, enabled):
        self.libraries.set_enabled(enabled)
        self.models.set_enabled(enabled)
        self.optional.set_enabled(enabled)
        self.continue_button.state(["!disabled" if enabled and self.can_continue else "disabled"])

    def _set_status(self, label, percent, *, animate=True):
        self.status.configure(text=label)
        self._set_progress(percent, animate=animate)

    def _set_progress(self, percent, *, animate=True):
        self.percent = percent
        if percent is None:
            self.progress_text.configure(text="")
            if animate and not self.animating:
                self.progress.configure(mode="indeterminate", value=0)
                self.progress.start(16)
                self.animating = True
            elif not animate and self.animating:
                self.progress.stop()
                self.animating = False
        else:
            if self.animating:
                self.progress.stop()
                self.animating = False
            self.progress.configure(mode="determinate", value=percent)
            self.progress_text.configure(text=f"{percent}%")

    def _submit(self, work, finished):
        self.on_done = finished
        self.job = self.executor.submit(work)

    def _report(self, label, percent):
        self.messages.put((label, percent))

    def _append_log(self, lines):
        follow = self.terminal.yview()[1] >= 1.0
        self.terminal.configure(state="normal")
        self.terminal.insert("end", "\n".join(lines) + "\n")
        excess = int(self.terminal.index("end-1c").split(".")[0]) - 1 - _LOG_MAX_LINES
        if excess > 0:
            self.terminal.delete("1.0", f"{excess + 1}.0")
        self.terminal.configure(state="disabled")
        if follow:
            self.terminal.see("end-1c")

    def _poll(self):
        job_finished = self.job is not None and self.job.done()
        while True:
            try:
                label, percent = self.messages.get_nowait()
            except Empty:
                break
            if not self.closing:
                self._set_status(label, percent)

        lines = []
        while True:
            try:
                lines.append(self.log_lines.get_nowait())
            except Empty:
                break
        if lines:
            self._append_log(lines)

        if job_finished:
            if self.closing:
                self.finish()
                return
            job, finished = self.job, self.on_done
            self.job = None
            self.on_done = None
            finished(job.result())
            if self.ready:
                return
        elif self.retry_time is not None:
            remaining = math.ceil(self.retry_time - monotonic())
            if remaining <= 0:
                self._start_attempt(resuming=True)
            else:
                self._update_countdown(self.pending[0], remaining)
        self.poll_timer = self.root.after(25, self._poll)

    def _complete(self):
        self._set_status(self._text("Đã kiểm tra xong.", "Check complete."), 100)
        self.root.update_idletasks()
        self.ready = True
        self.finish()

    def _close(self):
        self.closing = True
        self.retry_time = None
        self.retry.pack_forget()
        self._set_enabled(False)
        pausing = self.pause_button is not None and bool(self.pause_button.winfo_manager())
        if pausing:
            self.pause_requested.set()
            self.pause_button.pack_forget()
        if self.job is None or self.job.done():
            self.finish()
        else:
            if pausing:
                message = self._text("Đang tạm dừng tải…", "Pausing download…")
            else:
                message = self._text(
                    "Đang chờ thao tác hiện tại hoàn tất để đóng…",
                    "Waiting for the current operation to finish before closing…",
                )
            self._set_status(message, self.percent, animate=False)


def run_setup(items: Sequence[InstallationItem], *, parent=None, install_now=False, batch_progress=False,
              allow_pause=False, lang="VI") -> bool:
    """Run startup setup or open a modal to review or install missing models."""
    if parent is None:
        set_process_app_id()
        root = tk.Tk()
        finish = root.quit
        wait = root.mainloop
    else:
        previous_grab = parent.grab_current()
        root = tk.Toplevel(parent)
        root.transient(parent)
        closed = tk.BooleanVar(master=root)
        finish = lambda: closed.set(True)
        wait = lambda: root.wait_variable(closed)
        root.bind("<Destroy>", lambda event: finish() if event.widget is root else None)
    try:
        if parent is None:
            def fail_closed(exc_type, exc, traceback):
                logging.getLogger(__name__).error("Startup setup failed", exc_info=(exc_type, exc, traceback))
                finish()
            root.report_callback_exception = fail_closed
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-trans-setup") as executor:
            window = _SetupWindow(
                root, items, executor, finish, install_now=install_now,
                offer_optional=parent is not None and not install_now, batch_progress=batch_progress,
                allow_pause=allow_pause, lang=lang,
            )
            try:
                if parent is not None:
                    root.grab_set()
                wait()
            finally:
                if root.winfo_exists():
                    window.stop_timers()
            return window.ready and not window.closing
    finally:
        if parent is None and "report_callback_exception" in root.__dict__:
            del root.report_callback_exception
        if root.winfo_exists():
            root.destroy()
        if parent is not None and previous_grab is not None and previous_grab.winfo_exists():
            previous_grab.grab_set()
