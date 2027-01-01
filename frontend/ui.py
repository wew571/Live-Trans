import logging
import os
from collections import deque
from dataclasses import replace
from functools import partial
from pathlib import Path
import queue
import tkinter as tk
from tkinter import filedialog, font as tkfont
from frontend.seasonal import Backdrop, GlassLabel, SAKURA, INK, METRICS
import customtkinter as ctk
from PIL import Image
import keyboard
from win32gui import error as Win32Error

from core import configure_runtime
from core import app_update
from core.config import APP_ICON_PATH, APP_NAME, ASSETS_DIR
from core.game.live_game_dictionary import (
    GameDictionary, desktop_game_id, game_dictionary_path, list_game_dictionaries, window_game_id,
)
from core.game.live_game_script import GameScript, list_game_scripts, path_game_id, script_path
from core.live.live_text_processing import canonical_live_key
from core.live.live_translation import LiveUpdate, TranslatedLine, WindowCrop, _supported_kwargs
from core.live.system_monitor import SystemMonitor, SystemSnapshot
from core.live.win_timer import HighResTimerLease
from core.settings.ocr_settings import (
    DEFAULT_JA_MODEL, FLOW_DIRECT, FLOW_NLLB_VINAI, INTERFACE_MINIMAL, TEXT_HOOK_DET_SIZE,
)
from core.settings.qwen_rules import load_rule_slots, parse_crop_rule
from core.setup.setup_models import available_model_settings, model_items, ocr_model_ready
from core.window_capture import list_windows, open_window_capture
from frontend.app_update import AppUpdates, LABELS as UPDATE_LABELS
from frontend.live.game_dictionary_window import (
    GameDictionaryWindow, GameScriptWindow, SpeakerBoxesWindow, SpeakerLabelWindow, LABELS as DICTIONARY_LABELS,
)
from frontend.guide.guide_window import GuideWindow
from frontend.performance_window import (
    PerformanceHistory, PerformanceWindow, format_latency as _format_latency,
    latency_color as _latency_color, metric_color as _metric_color,
)
from frontend.live.live_game_layout import (
    load_desktop_script_selection, load_desktop_selection, load_layout,
    save_desktop_script_selection, save_desktop_selection, save_layout,
)
from frontend.live.live_overlay import (
    HOOK_FALLBACK_POLICY, LiveOverlay, RegionPicker, hook_fallback_boxes,
    primary_screen_region, set_capture_exclusion, virtual_screen_region,
)
from frontend.settings.ocr_settings_window import OCRSettingsWindow
from frontend.settings.web_settings import WebSettingsSession
from frontend.settings.web_settings_host import WebSettingsWindow
from frontend.windows_shell import set_process_app_id, set_taskbar_window

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")
_LOG = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[1]
_INFERENCE_STATUS = {
    "starting": "status_live_starting",
    "loading_ocr": "status_live_loading_ocr",
    "recognizing": "status_live_recognizing",
    "loading_qwen": "status_live_loading_qwen",
    "loading_translator": "status_live_loading_translator",
    "translating": "status_live_translating",
}
_MODEL_STARTUP_PHASES = {"starting", "loading_ocr", "loading_qwen", "loading_translator"}
_IDLE_UI_POLL_MS = 16
_ACTIVE_UI_POLL_MS = 4

# Từ điển hỗ trợ đa ngôn ngữ
LANG_TEXTS = {
    "VI": {
        "sub_logo": "Trình dịch Desktop",
        "system_title": "HỆ THỐNG",
        "system_overlay_btn": "Overlay",
        "system_chart_btn": "Biểu đồ",
        "system_speed": "Token/s",
        "btn_area": " Chọn vùng",
        "btn_clear": " Xóa đè",
        "btn_settings": " Cài đặt",
        "btn_setup": "Quản lý mô hình",
        "btn_guide": "Hướng dẫn",
        "btn_quit": " Đóng ứng dụng",
        "status_title": "TRẠNG THÁI",
        "hook_on": "Bật",
        "hook_off": "Tắt",
        "btn_pick_game": "Chọn game (.exe)",
        "hook_game_dialog": "Chọn tệp .exe chạy game trong thư mục cài đặt",
        "status_pick_game": "Hãy chọn game đang chạy hoặc tệp .exe",
        "status_hook_waiting": "Đang chờ lời thoại…",
        "status_hook_pick_stream": "Chọn luồng lời thoại để bắt đầu dịch",
        "status_hook_unsupported": "Game chưa hỗ trợ Text Hook",
        "status_hook_not_running": "Hãy mở game rồi bấm Bắt đầu",
        "status_hook_error": "Lỗi Text Hook",
        "hook_pick_running_game": "Chọn cửa sổ game",
        "hook_pick_stream": "Chọn luồng chữ",
        "hook_primary_off": "Không dùng",
        "hook_use_stream": "Dịch luồng này",
        "hook_secondary_off": "Luồng 2: Không dùng",
        "hook_secondary_prefix": "Luồng 2",
        "hook_speaker_auto": "Tên: Tự động",
        "hook_speaker_off": "Tên: Không dùng",
        "hook_speaker_prefix": "Tên",
        "hook_discover_ocr": "Tự dò bằng OCR",
        "status_hook_discovering": "Đang chụp câu thoại mẫu để tự dò hàm Hook...",
        "hook_stream_waiting": "Hiện lời thoại trong game để tìm luồng chữ.",
        "hook_stream_idle": "Bắt đầu Text Hook để tìm luồng chữ trong game.",
        "area_fullscreen": "Vùng: Toàn màn hình",
        "area_prefix": "Phân vùng quét",
        "history_title": "BẢNG ĐỐI CHIẾU CÂU DỊCH",
        "history_orig": "GỐC",
        "history_trans": "DỊCH",
        "status_ready": "Sẵn sàng",
        "live_capture_desktop": "Dịch vùng màn hình",
        "live_capture_window": "Dịch cửa sổ để quay",
        "btn_pick_window": "Chọn cửa sổ",
        "btn_whole_window": "Toàn cửa sổ",
        "window_crop_set": "Đã chọn vùng",
        "status_focus_window": "Đưa cửa sổ nguồn ra trước rồi chọn lại vùng",
        "status_live_focus_window": "Chuyển sang cửa sổ nguồn để xem bản dịch",
        "status_pick_window": "Hãy chọn cửa sổ để dịch",
        "status_no_windows": "Không tìm thấy cửa sổ để dịch",
        "status_restore_window": "Mở lại cửa sổ nguồn rồi thử lại",
        "status_window_paused": "Đang chờ cửa sổ nguồn",
        "btn_live_start": " Bắt đầu (`)",
        "btn_live_stop": " Dừng (`)",
        "live_capture_once": "Dịch một lần",
        "status_once_busy": "Đang dịch…",
        "status_once_empty": "Không tìm thấy chữ",
        "status_once_resized": "Cửa sổ đã đổi kích thước. Bắt đầu dịch để chụp lại.",
        "btn_fullscreen": "Toàn màn hình",
        "status_live_waiting": "Đang tìm văn bản…",
        "status_live_starting": "Đang khởi động phiên dịch…",
        "status_live_loading_ocr": "Đang nạp model OCR…",
        "status_live_recognizing": "Đang nhận dạng văn bản…",
        "status_live_loading_qwen": "Đang nạp Qwen…",
        "status_live_loading_translator": "Đang nạp model dịch…",
        "status_live_translating": "Đang dịch…",
        "status_live_running": "Đang dịch trực tiếp",
        "status_live_error": "Lỗi dịch trực tiếp",
        "status_missing_models": "Mở Quản lý mô hình để tải các mục còn thiếu",
        "pick_area": "Kéo để chọn vùng · Nhấn Esc để hủy",
        "btn_cancel": "Hủy",
    },
    "EN": {
        "sub_logo": "Desktop Translator",
        "system_title": "SYSTEM",
        "system_overlay_btn": "Overlay",
        "system_chart_btn": "Charts",
        "system_speed": "Token/s",
        "btn_area": " Select Area",
        "btn_clear": " Clear Overlay",
        "btn_settings": " Settings",
        "btn_setup": "Model Manager",
        "btn_guide": "Guide",
        "btn_quit": " Quit Application",
        "status_title": "STATUS",
        "hook_on": "On",
        "hook_off": "Off",
        "btn_pick_game": "Choose game (.exe)",
        "hook_game_dialog": "Choose the game's .exe in its installation folder",
        "status_pick_game": "Choose a running game or its .exe",
        "status_hook_waiting": "Waiting for dialogue…",
        "status_hook_pick_stream": "Choose a dialogue stream to start translating",
        "status_hook_unsupported": "Text Hook does not support this game",
        "status_hook_not_running": "Open the game and press Start",
        "status_hook_error": "Text Hook error",
        "hook_pick_running_game": "Choose game window",
        "hook_pick_stream": "Choose text stream",
        "hook_primary_off": "Off",
        "hook_use_stream": "Translate stream",
        "hook_secondary_off": "Stream 2: Off",
        "hook_secondary_prefix": "Stream 2",
        "hook_speaker_auto": "Name: Auto",
        "hook_speaker_off": "Name: Off",
        "hook_speaker_prefix": "Name",
        "hook_discover_ocr": "Auto-find (OCR)",
        "status_hook_discovering": "Capturing sample dialogue for OCR hook discovery...",
        "hook_stream_waiting": "Display dialogue in the game to find text streams.",
        "hook_stream_idle": "Start Text Hook to find text streams in the game.",
        "area_fullscreen": "Area: Fullscreen",
        "area_prefix": "Scan area",
        "history_title": "TRANSLATION COMPARISON",
        "history_orig": "ORIGINAL",
        "history_trans": "TRANSLATION",
        "status_ready": "Ready",
        "live_capture_desktop": "Translate screen area",
        "live_capture_window": "Translate window for recording",
        "btn_pick_window": "Choose window",
        "btn_whole_window": "Whole window",
        "window_crop_set": "Area selected",
        "status_focus_window": "Bring the source window forward, then select the area again",
        "status_live_focus_window": "Switch to the source window to see translations",
        "status_pick_window": "Choose a window to translate",
        "status_no_windows": "No windows available to translate",
        "status_restore_window": "Restore the source window and try again",
        "status_window_paused": "Waiting for the source window",
        "btn_live_start": " Start (`)",
        "btn_live_stop": " Stop (`)",
        "live_capture_once": "Translate once",
        "status_once_busy": "Translating…",
        "status_once_empty": "No text found",
        "status_once_resized": "The window resized. Start translation to capture it again.",
        "btn_fullscreen": "Full screen",
        "status_live_waiting": "Looking for text…",
        "status_live_starting": "Starting translation session…",
        "status_live_loading_ocr": "Loading the OCR model…",
        "status_live_recognizing": "Recognizing text…",
        "status_live_loading_qwen": "Loading Qwen…",
        "status_live_loading_translator": "Loading the translation model…",
        "status_live_translating": "Translating…",
        "status_live_running": "Translating live",
        "status_live_error": "Live translation error",
        "status_missing_models": "Open Model Manager to install the missing items",
        "pick_area": "Drag to select an area · Press Esc to cancel",
        "btn_cancel": "Cancel",
    }
}


class FloatingWidget(ctk.CTkToplevel):
    """Thanh công cụ nổi nhỏ gọn ở góc màn hình khi thu nhỏ ứng dụng chính."""
    _STANDALONE_SIZE = (275, 40)
    _DOCKED_SIZE = (275, 36)

    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self._is_docked = False
        self._on_docked_drag = None
        self._standalone_pos: tuple[int, int] = (10, 10)
        self._pos: tuple[int, int] = self._standalone_pos
        self._drag_offset_x = 0
        self._drag_offset_y = 0
        self.overrideredirect(True)
        if os.name == "nt":
            self.attributes("-toolwindow", True)
        self.title(f"{APP_NAME} · Controls")
        self.attributes("-topmost", True)
        self.configure(fg_color="#181825")

        self.geometry(f"{self._STANDALONE_SIZE[0]}x{self._STANDALONE_SIZE[1]}+{self._pos[0]}+{self._pos[1]}")

        self._shell = ctk.CTkFrame(
            self, fg_color="#181825", corner_radius=0, border_width=0, border_color="#181825",
        )
        self._shell.pack(fill="both", expand=True)
        self._theme = Backdrop(self, SAKURA, controls=True)
        self._theme.add(self._shell, 0.63)

        # Chấm tròn hiển thị trạng thái hoạt động (Xanh/Cam)
        self.status_dot = GlassLabel(
            self._shell, text="●", font=ctk.CTkFont(size=14), text_color="#a6e3a1"
        )
        self.status_dot.pack(side="left", padx=(10, 5))

        # Khởi tạo nhãn trạng thái dựa trên ngôn ngữ hiện tại của cha
        initial_status = self.parent.status_label.cget("text").splitlines()[0]
        self.status_text = GlassLabel(
            self._shell, text="", font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color=INK
        )
        self.status_text.pack(side="left", padx=2)
        self.update_status(initial_status, self.parent.status_label.cget("text_color"))

        # Nút khôi phục lại giao diện lớn
        self.btn_restore = ctk.CTkButton(
            self._shell,
            image=ctk.CTkImage(
                light_image=Image.open(os.path.join(ASSETS_DIR, "open_icon.png")),
                dark_image=Image.open(os.path.join(ASSETS_DIR, "open_icon.png")),
                size=(18, 18)
            ),
            text="", width=26, height=26, corner_radius=13,
            fg_color="#313244", hover_color="#45475a",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.parent.restore_dashboard
        )
        self.btn_restore.pack(side="right", padx=(2, 5))

        # Nút chọn vùng quét trực tiếp trên widget nổi
        self.btn_area = ctk.CTkButton(
            self._shell,
            image=ctk.CTkImage(
                light_image=Image.open(os.path.join(ASSETS_DIR, "zone.png")),
                dark_image=Image.open(os.path.join(ASSETS_DIR, "zone.png")),
                size=(16, 16)
            ),
            text="",
            width=26,
            height=26,
            corner_radius=13,
            fg_color="#313244",
            hover_color="#45475a",
            command=self.parent.start_area_selection
        )
        self.btn_area.pack(side="right", padx=2)

        # Nút dịch nhanh trực tiếp trên widget nổi
        self.btn_quick_scan = ctk.CTkButton(
            self._shell,
            image=ctk.CTkImage(
                light_image=Image.open(os.path.join(ASSETS_DIR, "translate_icon.png")),
                dark_image=Image.open(os.path.join(ASSETS_DIR, "translate_icon.png")),
                size=(18, 18)
            ),
            text="",
            width=26,
            height=26,
            corner_radius=13,
            fg_color="#313244",
            hover_color="#45475a",
            command=self.parent.trigger_scan
        )
        self.btn_quick_scan.pack(side="right", padx=2)

        # Logic kéo thả (Drag and Drop) trên nền và nhãn trạng thái
        for widget in (self, self._shell, self.status_dot, self.status_text):
            widget.bind("<Button-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)

    @property
    def is_docked(self) -> bool:
        return self._is_docked

    def set_docked(
        self,
        docked: bool,
        *,
        x: int | None = None,
        y: int | None = None,
        on_drag=None,
        keep_position: bool = False,
    ) -> None:
        self._is_docked = bool(docked)
        self._on_docked_drag = on_drag if self._is_docked else None
        if self._is_docked:
            self.configure(fg_color="#11111b")
            self._shell.configure(corner_radius=8, border_width=1, border_color="#313244")
            try:
                self.attributes("-alpha", 0.88)
            except Exception:
                pass
            nx = self._pos[0] if x is None else int(x)
            ny = self._pos[1] if y is None else int(y)
            self._pos = (nx, ny)
            w, h = self._DOCKED_SIZE
            self.geometry(f"{w}x{h}+{nx}+{ny}")
        else:
            self.configure(fg_color="#181825")
            self._shell.configure(corner_radius=0, border_width=0, border_color="#181825")
            try:
                self.attributes("-alpha", 1.0)
            except Exception:
                pass
            if keep_position:
                self._standalone_pos = self._pos
            else:
                self._pos = self._standalone_pos
            w, h = self._STANDALONE_SIZE
            self.geometry(f"{w}x{h}+{self._pos[0]}+{self._pos[1]}")

    def _start_drag(self, event):
        self._drag_offset_x = event.x_root - self._pos[0]
        self._drag_offset_y = event.y_root - self._pos[1]

    def _on_drag(self, event):
        nx = event.x_root - self._drag_offset_x
        ny = event.y_root - self._drag_offset_y
        if self._is_docked and self._on_docked_drag is not None:
            self._on_docked_drag(nx, ny)
            return
        self._pos = (nx, ny)
        self._standalone_pos = self._pos
        self.geometry(f"+{nx}+{ny}")

    def update_status(self, text, color_hex):
        self.status_text.configure(text=text if len(text) < 27 else f"{text[:24]}…")
        self.status_dot.configure(text_color=color_hex)

    def show_live_activity(self, active):
        self.btn_quick_scan.configure(fg_color="#f38ba8" if active else "#313244")

    def show_area_control(self, visible):
        if not visible:
            self.btn_area.pack_forget()
        elif not self.btn_area.winfo_manager():
            self.btn_area.pack(before=self.btn_quick_scan, side="right", padx=2)


class SystemOverlayWindow(ctk.CTkToplevel):
    """Thanh HUD nổi hiển thị thông số CPU / GPU / VRAM / RAM / Token/s / Độ trễ đè lên game."""

    def __init__(self, parent, *, position: tuple[int, int] = (10, 10), on_close=None, on_move=None):
        super().__init__(parent)
        self._on_close = on_close
        self._on_move = on_move
        self._pos: tuple[int, int] = (int(position[0]), int(position[1]))
        self._drag_x = 0
        self._drag_y = 0
        self.overrideredirect(True)
        if os.name == "nt":
            self.attributes("-toolwindow", True)
        self.title(f"{APP_NAME} · System")
        self.attributes("-topmost", True)
        try:
            self.attributes("-alpha", 0.88)
        except Exception:
            pass
        self.configure(fg_color="#11111b")
        self.geometry(f"+{self._pos[0]}+{self._pos[1]}")

        shell = ctk.CTkFrame(
            self, fg_color="#181825", corner_radius=8, border_width=1, border_color="#313244",
        )
        shell.pack(fill="both", expand=True)
        self._theme = Backdrop(self, SAKURA, controls=True)
        self._theme.add(shell, 0.68)
        self._labels = {}
        self._font = tkfont.Font(root=self, family="Consolas", size=10, weight="bold")
        self._pixel = tk.PhotoImage(master=self, width=1, height=1)

        def label(text, color, sample, gap):
            widget = tk.Label(shell, image=self._pixel, compound="center", font=self._font,
                              width=self._font.measure(sample)+2, height=self._font.metrics("linespace")+3,
                              bd=0, padx=0, pady=0, fg=color, bg="#332138", text=text)
            widget.pack(side="left", padx=(gap, 0), pady=3)
            widget.bind("<Button-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)
            self._theme.add(widget, 0.68)
            return widget

        for index, (key, title, sample) in enumerate((
            ("cpu", "CPU", "100%"), ("gpu", "GPU", "100%"),
            ("vram", "VRAM", "12.3/16G"), ("ram", "RAM", "12.3/32G"),
            ("speed", "TOK", "99.9 t/s"), ("latency", "LAT", "999ms"),
        )):
            if index:
                label("│", "#ba9cb7", "│", 2)
            label(title, METRICS["tps" if key == "speed" else key], title, 2 if index else 8)
            self._labels[key] = label("—", INK, sample, 2)

        btn_close = ctk.CTkButton(
            shell, text="×", width=20, height=20, corner_radius=5,
            fg_color="#50344e", hover_color="#873d61", text_color=INK,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            command=self._handle_close,
        )
        btn_close.pack(side="right", padx=(4, 5), pady=3)
        shell.bind("<Button-1>", self._start_drag)
        shell.bind("<B1-Motion>", self._on_drag)
        self.update_idletasks()

    def move_to(self, x: int, y: int) -> None:
        self._pos = (int(x), int(y))
        self.geometry(f"+{self._pos[0]}+{self._pos[1]}")

    def _start_drag(self, event):
        self._drag_x = event.x_root - self._pos[0]
        self._drag_y = event.y_root - self._pos[1]

    def _on_drag(self, event):
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.move_to(x, y)
        if self._on_move is not None:
            self._on_move((x, y))

    def _handle_close(self):
        if self._on_close is not None:
            self._on_close()
        else:
            self.destroy()

    def update_metrics(
        self,
        snap: SystemSnapshot,
        tokens_per_second: float | None,
        latency_ms: float | None = None,
    ) -> None:
        if not self.winfo_exists():
            return

        def memory(used, total):
            return f"{used:.1f}/{total:.0f}G" if used is not None and total is not None else "—"

        values = {
            "cpu": f"{snap.cpu_percent:.0f}%" if snap.cpu_percent is not None else "—",
            "gpu": f"{snap.gpu_percent:.0f}%" if snap.gpu_percent is not None else "—",
            "vram": memory(snap.vram_used_gb, snap.vram_total_gb),
            "ram": memory(snap.ram_used_gb, snap.ram_total_gb),
            "speed": f"{tokens_per_second:.1f} t/s" if tokens_per_second and tokens_per_second > 0 else "— t/s",
            "latency": _format_latency(latency_ms),
        }
        for key, value in values.items():
            label = self._labels[key]
            if value != label.cget("text"):
                width = max(int(label.cget("width")), self._font.measure(value)+2)
                label.configure(text=value, width=width, fg="#c6aec9" if value.startswith("—") else INK)


class ControlPanel(ctk.CTk):
    def __init__(self, *, live_session_factory=None, live_overlay_factory=LiveOverlay, system_monitor=None):
        configure_runtime()
        set_process_app_id()
        super().__init__()

        self._app_version = app_update.display_version(_ROOT)
        self.title(f"{APP_NAME} v{self._app_version}")
        self.geometry("700x520")
        self.resizable(False, False)
        self.attributes("-topmost", True)
        self.configure(fg_color="#11111b")
        self.iconbitmap(str(APP_ICON_PATH))

        self.current_lang = "VI"
        self._desktop_area = None
        self._desktop_speaker_box = None
        self._picker = None
        self._closing = False
        self._setup_open = False
        self._ui_actions = queue.SimpleQueue()
        self._status = ("status_ready", "#a6e3a1", "")
        self.floating_widget = None
        self._ocr_settings = available_model_settings(_ROOT)
        self._active_qwen_context = self._ocr_settings.qwen_context
        self._token_count = 0
        self._tokens_per_second: float | None = None
        self._last_latency_ms: float | None = None
        self._system_monitor = system_monitor if system_monitor is not None else SystemMonitor()
        self._system_snapshot = SystemSnapshot()
        self._system_overlay: SystemOverlayWindow | None = None
        self._system_overlay_pos: tuple[int, int] = (10, 10)
        self._performance_history = PerformanceHistory()
        self._performance_window: PerformanceWindow | None = None
        self._last_performance_event: tuple[float | None, float | None] | None = None
        self._floating_dock_offset_y: int = 28
        self._system_poll_id = None
        self._settings_window = None
        self._dictionary_window = None
        self._script_window = None
        self._speaker_boxes_window = None
        self._speaker_editor = None
        self._layout_root = game_dictionary_path("region-layouts").parent / "region-layouts"
        self._desktop_dictionary_id = load_desktop_selection(self._layout_root)
        if self._desktop_dictionary_id is not None:
            try:
                game_dictionary_path(self._desktop_dictionary_id)
            except ValueError:
                self._desktop_dictionary_id = None
        self._desktop_script_id = load_desktop_script_selection(self._layout_root)
        if self._desktop_script_id is not None:
            try:
                script_path(self._desktop_script_id)
            except ValueError:
                self._desktop_script_id = None
        self._window_dictionary_id = None
        self._active_dictionary = None
        self._active_dictionary_id = None
        self._active_script = None
        self._active_script_id = None
        self._guide_window = None
        self._live_session_factory = live_session_factory or self._create_live_session
        self._live_overlay_factory = live_overlay_factory
        self._live_session = None
        self._retired_live_sessions = []
        self._live_session_crops = None
        self._live_overlay = None
        self._live_region = None
        self._once_region = None
        self._once_request_id = None
        self._completed_once_id = None
        self._rendered_lines = ()
        self._once_mode = False
        self._live_capture_mode = "desktop"
        self._live_window = None
        self._live_window_crop = None
        self._extra_crops = {"desktop": {}, "window": {}}
        self._live_window_paused = False
        self._last_live_pairs = set()
        self._last_canon_pairs: set[tuple[str, str]] = set()
        self._recent_live_history: deque[tuple[str, str]] = deque(maxlen=32)
        self._excluded_controls = []
        self._hook_session = None
        self._hook_target = None
        self._hook_region = None
        self._hook_pair = None
        self._hook_revision = 0
        self._hook_game_window = None
        self._hook_stream_choice = None
        self._hook_stream_ids = {}
        self._hook_secondary_ids: dict[str, str | None] = {}
        self._hook_speaker_ids: dict[str, str | None] = {}
        self._hook_active_canon_pairs: set[tuple[str, str]] = set()
        self._hook_logged_revision: int | None = None
        self._hook_logged_boxes: tuple[tuple[int, int, int, int], ...] = ()
        self._hook_logged_dual = False
        from core.live.live_text_hook import load_game_path

        self._hook_game_path = load_game_path(_ROOT)
        initial_desktop_id = self._desktop_script_id if self._ocr_settings.uses_game_script else self._desktop_dictionary_id
        self._restore_game_layout("desktop", initial_desktop_id)
        self._app_updates = AppUpdates(_ROOT, self.post_ui, self._show_update_notice, self._install_update)

        self._build_ui()
        self._show_update_notice()
        self._sync_capture_widgets()
        self._update_area_label()
        set_taskbar_window(self)
        self.bind("<Unmap>", self._on_minimize)
        self.bind("<Map>", self._on_restore, add="+")
        self.protocol("WM_DELETE_WINDOW", self.quit_all)
        try:
            self._translation_hotkey = keyboard.add_hotkey("`", lambda: self.post_ui(self.trigger_scan))
        except (ValueError, OSError, KeyError) as error:
            _LOG.warning("Could not register live translation hotkey: %s", error)
            self._translation_hotkey = None
        self._live_wakeup_pending = False
        self._flushed_live_in_tick = False
        self._timer_lease = HighResTimerLease()
        self._poll_id = self.after(_IDLE_UI_POLL_MS, self._poll_activity)
        self._system_poll_id = self.after(50, self._poll_system_metrics)
        if "btn_system_overlay" in self.__dict__:
            self.toggle_system_overlay()
        self.after_idle(self._app_updates.check_automatically)

    def _create_live_session(self, *, capture_factory=None, frame_crop=None):
        from core.translation.live_models import LiveModelClient
        from core.live.live_translation import LiveTranslationSession

        fps = os.getenv("LIVE_CAPTURE_FPS", "30").strip()
        if fps not in {"30", "60"}:
            raise ValueError("LIVE_CAPTURE_FPS must be 30 or 60.")
        settings = self._ocr_settings
        direct = settings.flow == FLOW_DIRECT
        crops = self._live_session_crops
        if crops is None:
            crops = self._session_crops()
        dictionary = None
        if settings.uses_game_dictionary:
            game_id = getattr(self, "_current_dictionary_id", lambda: None)()
            game_label = self._live_window.title if game_id and self._live_capture_mode == "window" else None
            dictionary = self._load_game_dictionary(game_id, game_label) if game_id else GameDictionary()
            self._active_dictionary = dictionary
            self._active_dictionary_id = game_id
        script = None
        if settings.uses_game_script:
            game_id = getattr(self, "_current_script_id", lambda: None)()
            game_label = self._live_window.title if game_id and self._live_capture_mode == "window" else None
            script = self._load_game_script(game_id, game_label) if game_id else GameScript()
            self._active_script = script
            self._active_script_id = game_id
        return LiveTranslationSession(
            partial(LiveModelClient, ocr_settings=replace(settings, qwen_context=self._active_qwen_context)),
            capture_fps=int(fps), capture_factory=capture_factory, frame_crop=frame_crop if not crops else None,
            group_dialogue=direct, frame_crops=crops, history_turns=settings.history_turns if direct else 0,
            post_translation_delay_ms=settings.post_translation_delay_ms,
            use_vision=direct and settings.qwen_vision,
            prepare_models=True,
            game_dictionary=dictionary,
            game_script=script,
            on_update=getattr(self, "_notify_live_update", None),
        )

    def _configure_live_session(self, crops=None):
        if self._live_session is None:
            return
        settings = self._ocr_settings
        if crops is None:
            crops = self._session_crops()
        frame_crop = self._live_window_crop if self._live_capture_mode == "window" and not crops else None
        self._live_session.configure_live(
            frame_crop=frame_crop, frame_crops=crops,
            history_turns=settings.history_turns if settings.flow == FLOW_DIRECT else 0,
            post_translation_delay_ms=settings.post_translation_delay_ms,
        )
        self._live_session_crops = crops

    def _session_crops(self):
        settings = self._ocr_settings
        slots = {rule.id: parse_crop_rule(rule.text) for rule in load_rule_slots(_ROOT)} if (
            settings.flow == FLOW_DIRECT
        ) else {}
        regions = self._crop_regions()
        combined = settings.uses_game_dictionary
        if (settings.crop_count == 1 and settings.crop_rule_slots[0] not in slots
                and not (combined and any(crop.speaker_box is not None for _, crop in regions))):
            return ()
        if settings.crop_count == 1 and self._live_capture_mode == "desktop":
            speaker_box = self._desktop_speaker_box if combined else None
            regions = ((0, WindowCrop(0, 0, 1, 1, speaker_box=speaker_box)),)
        elif self._live_capture_mode == "desktop" and settings.crop_count > 1 and regions:
            capture_region = self._desktop_capture_region()
            regions = tuple(
                (index, replace(WindowCrop.from_selection(rect, capture_region), speaker_box=crop.speaker_box))
                for index, crop, rect in self._desktop_crop_rects(regions)
            )
        else:
            if settings.crop_count == 1 and not regions:
                regions = ((0, WindowCrop(0, 0, 1, 1)),)
        return tuple(
            (crop, *slots.get(settings.crop_rule_slots[index], ("dialogue", "")))
            for index, crop in regions
        )

    def _create_window_live_session(self, target):
        return self._create_live_session(
            capture_factory=lambda: open_window_capture(target.hwnd), frame_crop=self._live_window_crop,
        )

    def _open_ocr_settings(self):
        if self._settings_window is not None and self._settings_window.winfo_exists():
            self._settings_window.focus_set()
            return
        if self._ocr_settings.settings_interface == INTERFACE_MINIMAL:
            self._open_native_ocr_settings()
            return
        session = WebSettingsSession(
            self, _ROOT, self._ocr_settings, self.current_lang, self._apply_ocr_settings,
            on_update=self._update_action,
            on_dictionary=self._open_game_dictionary,
            on_speaker_boxes=self._open_speaker_boxes,
            on_script=self._open_game_script,
            on_rules_changed=self._on_rules_changed,
            on_auxiliary_window=self._exclude_auxiliary_window,
        )
        was_topmost = self.attributes("-topmost")
        was_disabled = self.attributes("-disabled")

        def restore_dashboard():
            self.attributes("-topmost", was_topmost)
            self.attributes("-disabled", was_disabled)

        def fallback():
            if not self._closing and self._settings_window is window:
                restore_dashboard()
                self._open_native_ocr_settings()

        def closed():
            session.close()
            if self._settings_window is window:
                restore_dashboard()
                self._settings_window = None

        try:
            window = WebSettingsWindow(self, session.request, fallback, closed)
        except OSError:
            self._open_native_ocr_settings()
        else:
            self._settings_window = window
            # Tk grabs cannot make a window in the WebView process modal.
            self.attributes("-topmost", False)
            self.attributes("-disabled", True)

    def _open_native_ocr_settings(self):
        window = OCRSettingsWindow(
            self, _ROOT, self._ocr_settings, self.current_lang, self._apply_ocr_settings,
            on_update=self._update_action,
            on_dictionary=self._open_game_dictionary,
            on_speaker_boxes=self._open_speaker_boxes,
            on_script=self._open_game_script,
            on_rules_changed=self._on_rules_changed,
            on_auxiliary_window=self._exclude_auxiliary_window,
        )
        self._settings_window = window
        if not self._exclude_auxiliary_window(window):
            self._settings_window = None

    def _open_speaker_boxes(self, settings_parent=None, *, appearance=None):
        window = self._speaker_boxes_window
        if window is not None and window.winfo_exists():
            window.focus_force()
            return window
        window = SpeakerBoxesWindow(
            settings_parent or self, self.current_lang, self._speaker_box_rows,
            self.start_area_selection, self._clear_speaker_box,
            settings_parent=settings_parent, appearance=appearance,
        )
        self._speaker_boxes_window = window
        window.show()
        if not self._exclude_auxiliary_window(window):
            self._speaker_boxes_window = None
            return None
        return window

    def _speaker_box_rows(self):
        settings = self._ocr_settings
        if not settings.uses_game_dictionary:
            return ()
        regions = dict(self._crop_regions())
        roles = {rule.id: parse_crop_rule(rule.text)[0] for rule in load_rule_slots(_ROOT)}
        source_ready = not self.hook_switch.get() and (
            self._live_capture_mode != "window" or self._live_window is not None
        )
        rows = []
        for index in range(settings.crop_count):
            crop = regions.get(index)
            if roles.get(settings.crop_rule_slots[index]) == "speaker":
                unavailable = "separate"
            elif not source_ready or (crop is None and settings.crop_count > 1):
                unavailable = "empty"
            else:
                unavailable = None
            rows.append((index, crop, unavailable is None, unavailable))
        return rows

    def _current_dictionary_id(self):
        return self._window_dictionary_id if self._live_capture_mode == "window" else self._desktop_dictionary_id

    def _current_script_id(self):
        if self.hook_switch.get() and self._hook_game_path is not None:
            return path_game_id(self._hook_game_path)
        if self._live_capture_mode == "window":
            return self._window_dictionary_id
        return self._desktop_script_id

    def _active_layout_profile_id(self):
        return self._current_script_id() if self._ocr_settings.uses_game_script else self._current_dictionary_id()

    def _load_game_dictionary(self, game_id, label=None):
        if game_id == self._active_dictionary_id and self._active_dictionary is not None:
            return self._active_dictionary
        return GameDictionary(game_dictionary_path(game_id), label=label)

    def _hook_game_title(self, target=None):
        target = target or self._hook_target or self._hook_game_window
        title = getattr(target, "title", None)
        if isinstance(title, str) and title.strip():
            return title
        return self._hook_game_path.stem if self._hook_game_path is not None else ""

    def _create_game_dictionary(self, label):
        game_id = desktop_game_id(label)
        dictionary = self._load_game_dictionary(game_id, label)
        if not game_dictionary_path(game_id).exists():
            dictionary.replace(())
        return game_id, label

    def _load_game_script(self, game_id, label=None):
        if game_id == self._active_script_id and self._active_script is not None:
            return self._active_script
        return GameScript(script_path(game_id), label=label)

    def _create_game_script(self, label):
        game_id = desktop_game_id(label)
        script = self._load_game_script(game_id, label)
        if not script_path(game_id).exists():
            script.replace(())
        return game_id, label

    def _open_game_dictionary(self, parent=None, *, appearance=None):
        window = self._dictionary_window
        if window is not None and window.winfo_exists():
            window.focus_force()
            return window
        catalog = dict(list_game_dictionaries())
        if self._window_dictionary_id and self._live_window is not None:
            catalog.setdefault(self._window_dictionary_id, self._live_window.title)
        active_id = self._current_dictionary_id()
        window = GameDictionaryWindow(
            parent or self, self.current_lang, catalog, active_id, self._desktop_dictionary_id,
            self._load_game_dictionary, self._create_game_dictionary, self._select_desktop_dictionary,
            self._refresh_game_dictionary, delete_profile=self._delete_game_dictionary,
            window_capture=self._live_capture_mode == "window",
            appearance=appearance,
        )
        self._dictionary_window = window
        window.show()
        if not self._exclude_auxiliary_window(window):
            self._dictionary_window = None
            return None
        return window

    def _open_game_script(self, parent=None, *, appearance=None):
        window = self._script_window
        if window is not None and window.winfo_exists():
            window.focus_force()
            return window
        catalog = dict(list_game_scripts())
        hook_game = self._hook_game_path if self.hook_switch.get() else None
        window_capture = hook_game is not None or self._live_capture_mode == "window"
        if hook_game is not None:
            catalog.setdefault(path_game_id(hook_game), self._hook_game_title())
        elif self._window_dictionary_id and self._live_window is not None:
            catalog.setdefault(self._window_dictionary_id, self._live_window.title)
        active_id = self._current_script_id()
        window = GameScriptWindow(
            parent or self, self.current_lang, catalog, active_id, self._desktop_script_id,
            self._load_game_script, self._create_game_script, self._select_desktop_script,
            self._refresh_game_script, delete_profile=self._delete_game_script,
            window_capture=window_capture,
            appearance=appearance,
        )
        self._script_window = window
        window.show()
        if not self._exclude_auxiliary_window(window):
            self._script_window = None
            return None
        return window

    def _delete_game_profile(self, game_id, profile, *, desktop_attr, active_attr, active_id_attr,
                             save_selection, on_refresh, on_clear_active=None):
        desktop_selected = game_id == getattr(self, desktop_attr)
        if desktop_selected:
            save_selection(self._layout_root, None)
        try:
            profile.delete()
        except OSError:
            if desktop_selected:
                save_selection(self._layout_root, game_id)
            raise
        if desktop_selected:
            setattr(self, desktop_attr, None)
        if profile is getattr(self, active_attr):
            if on_clear_active is not None:
                on_clear_active()
            if desktop_selected:
                setattr(self, active_id_attr, None)
            on_refresh(profile)

    def _close_speaker_editor(self):
        if self._speaker_editor is not None and self._speaker_editor.winfo_exists():
            self._speaker_editor.destroy()

    def _delete_game_dictionary(self, game_id, dictionary):
        self._delete_game_profile(
            game_id, dictionary,
            desktop_attr="_desktop_dictionary_id",
            active_attr="_active_dictionary",
            active_id_attr="_active_dictionary_id",
            save_selection=save_desktop_selection,
            on_refresh=self._refresh_game_dictionary,
            on_clear_active=self._close_speaker_editor,
        )

    def _delete_game_script(self, game_id, script):
        self._delete_game_profile(
            game_id, script,
            desktop_attr="_desktop_script_id",
            active_attr="_active_script",
            active_id_attr="_active_script_id",
            save_selection=save_desktop_script_selection,
            on_refresh=self._refresh_game_script,
        )

    def _select_desktop_profile(self, game_id, *, desktop_attr, window_attr, load_profile,
                                save_selection, persist_if_unrestored):
        previous = getattr(self, desktop_attr)
        if game_id == previous:
            return
        if game_id is not None:
            load_profile(game_id)
        save_selection(self._layout_root, game_id)
        setattr(self, desktop_attr, game_id)
        desktop_active = self._live_capture_mode == "desktop" and self._hook_session is None
        was_live = desktop_active and self._live_region is not None
        if desktop_active and self._live_session is not None:
            self._stop_live()
            self._close_live_session()
        if not self._restore_game_layout("desktop", game_id, clear=(previous is not None or not game_id)):
            if desktop_active and persist_if_unrestored():
                self._save_game_layout(game_id)
        if desktop_active:
            self._update_area_label()
            if was_live:
                self._start_live()
                window = getattr(self, window_attr)
                if window is not None and window.winfo_exists():
                    self._exclude_auxiliary_window(window)

    def _select_desktop_dictionary(self, game_id):
        self._select_desktop_profile(
            game_id,
            desktop_attr="_desktop_dictionary_id",
            window_attr="_dictionary_window",
            load_profile=self._load_game_dictionary,
            save_selection=save_desktop_selection,
            persist_if_unrestored=lambda: self._desktop_speaker_box is not None,
        )

    def _select_desktop_script(self, game_id):
        self._select_desktop_profile(
            game_id,
            desktop_attr="_desktop_script_id",
            window_attr="_script_window",
            load_profile=self._load_game_script,
            save_selection=save_desktop_script_selection,
            persist_if_unrestored=lambda: game_id is not None and bool(self._crop_regions()),
        )

    def _restore_game_layout(self, mode, game_id, *, clear=True):
        try:
            if game_id:
                game_dictionary_path(game_id)  # Validate persisted profile IDs before using them as filenames.
            crops = load_layout(self._layout_root, game_id, mode) if game_id else {}
        except ValueError:
            crops = {}
        if not crops and not clear:
            return False
        primary = crops.pop(0, None)
        self._extra_crops[mode] = crops
        if mode == "window":
            self._live_window_crop = primary
        else:
            self._desktop_area = self._crop_screen_region(primary, self.desktop_region()) if primary else None
            self._desktop_speaker_box = primary.speaker_box if primary else None
        return True

    def _save_game_layout(self, game_id):
        if not game_id:
            return
        try:
            game_dictionary_path(game_id)
            save_layout(self._layout_root, game_id, self._live_capture_mode, dict(self._crop_regions()))
        except (OSError, ValueError) as error:
            self._set_status("status_live_error", "#f38ba8", str(error))

    def _persist_game_layout(self):
        self._save_game_layout(self._active_layout_profile_id())

    def _refresh_game_dictionary(self, dictionary):
        if dictionary is self._active_dictionary and self._live_session is not None:
            request_id = self._live_session.refresh_game_dictionary()
            if type(request_id) is int and self._once_region is not None and self._once_request_id is None:
                self._completed_once_id = request_id

    def _refresh_game_script(self, script):
        if script is not self._active_script:
            return
        if self._hook_session is not None:
            self._hook_session.refresh_game_script()
        elif self._live_session is not None:
            request_id = self._live_session.refresh_game_script()
            if type(request_id) is int and self._once_region is not None and self._once_request_id is None:
                self._completed_once_id = request_id

    def _open_speaker_editor(self, line):
        if self._settings_window is not None and self._settings_window.winfo_exists():
            return
        if self._active_dictionary_id is None:
            self._open_game_dictionary()
            self._dictionary_window.show_message(DICTIONARY_LABELS[self.current_lang]["select_dictionary"])
            return
        if self._speaker_editor is not None and self._speaker_editor.winfo_exists():
            self._speaker_editor.focus_force()
            return
        dictionary = self._active_dictionary
        window = SpeakerLabelWindow(
            self, self.current_lang, line,
            lambda target, include_dialogue: self._save_speaker_label(dictionary, line, target, include_dialogue),
        )
        self._speaker_editor = window
        window.show()
        window.target.focus_set()
        if not self._exclude_auxiliary_window(window):
            self._speaker_editor = None

    def _save_speaker_label(self, dictionary, line, target, include_dialogue):
        dictionary.confirm_speaker(line.source, target, include_dialogue=include_dialogue)
        if dictionary is not self._active_dictionary:
            return
        region = self._live_region or self._once_region
        if region is not None and any(current is line for current in self._rendered_lines):
            self._rendered_lines = tuple(
                replace(current, translation=target.strip()) if current is line else current
                for current in self._rendered_lines
            )
            self._live_overlay.render(region, self._rendered_lines)
        self._refresh_game_dictionary(dictionary)

    def _update_action(self, action):
        return self._app_updates.action(action, self.current_lang)

    def _show_update_notice(self):
        update = self._app_updates.update
        if update is None:
            self.btn_app_update.pack_forget()
            return
        self.btn_app_update.configure(text=UPDATE_LABELS[self.current_lang]["available"].format(version=update.version))
        if not self.btn_app_update.winfo_manager():
            self.btn_app_update.pack(pady=5, padx=15, fill="x")

    def _install_update(self, update):
        if self._closing or self._setup_open:
            raise app_update.UpdateError("Close resource setup before installing")
        settings = self._settings_window
        pids = (settings.process_id,) if isinstance(settings, WebSettingsWindow) and settings.winfo_exists() else ()
        app_update.launch_installer(_ROOT, update, extra_pids=pids)
        self.after_idle(self.quit_all)

    def _active_hook_script(self, settings, target=None):
        if settings.uses_game_script and self._hook_game_path is not None:
            game_id = path_game_id(self._hook_game_path)
            script = self._load_game_script(game_id, self._hook_game_title(target))
            self._active_script = script
            self._active_script_id = game_id
            return script
        self._active_script = None
        self._active_script_id = None
        return None

    def _configure_hook_script(self, hook, settings):
        hook.configure_script(self._active_hook_script(settings))

    def _apply_ocr_settings(self, settings):
        previous = self._ocr_settings
        regions_changed = settings.crop_count != previous.crop_count
        history_changed = settings.history_turns != previous.history_turns
        delay_changed = settings.post_translation_delay_ms != previous.post_translation_delay_ms
        rules_changed = settings.crop_rule_slots != previous.crop_rule_slots
        temp_changed = settings.qwen_temperature != previous.qwen_temperature
        dual_hook_changed = settings.text_hook_dual_streams != previous.text_hook_dual_streams
        hook = self._hook_session
        pipeline_settings = replace(settings, crop_rule_slots=previous.crop_rule_slots) if hook is not None else settings
        pipeline_changed = not pipeline_settings.same_pipeline_as(previous)
        dictionary_changed = settings.uses_game_dictionary != previous.uses_game_dictionary
        script_changed = settings.uses_game_script != previous.uses_game_script
        live_mode_changed = hook is None and self._live_session is not None and (dictionary_changed or script_changed)
        resume_live = live_mode_changed and not pipeline_changed and self._live_region is not None
        if pipeline_changed or live_mode_changed:
            self._stop_live()
            self._close_live_session()
            if settings.flow == FLOW_DIRECT and settings.qwen_model != previous.qwen_model:
                self._active_qwen_context = settings.qwen_context
        self._ocr_settings = settings
        if hook is None and self._live_capture_mode == "desktop" and (dictionary_changed or script_changed):
            profile_id = self._desktop_script_id if settings.uses_game_script else (
                self._desktop_dictionary_id if settings.uses_game_dictionary else None
            )
            if profile_id is not None:
                self._restore_game_layout("desktop", profile_id, clear=False)
        if not pipeline_changed and not live_mode_changed:
            if hook is not None:
                context_requeue = settings.flow == FLOW_DIRECT and (history_changed or rules_changed or regions_changed)
                if settings.flow == FLOW_DIRECT and temp_changed:
                    hook.configure_temperature(settings.qwen_temperature, requeue=not context_requeue)
                if context_requeue:
                    hook.configure_context(history_turns=settings.history_turns, rules=self._hook_dialogue_rules(settings))
                if script_changed:
                    self._configure_hook_script(hook, settings)
                if dual_hook_changed:
                    configure_dual = getattr(hook, "configure_dual_streams", None)
                    if callable(configure_dual):
                        configure_dual(settings.text_hook_dual_streams)
                    if not settings.text_hook_dual_streams:
                        self._hook_pair = None
                        if self._live_overlay is not None:
                            self._live_overlay.clear()
            else:
                if settings.flow == FLOW_DIRECT and temp_changed and self._live_session is not None:
                    self._live_session.configure_temperature(settings.qwen_temperature)
                if regions_changed or history_changed or delay_changed:
                    self._apply_live_configuration(regions_changed)
        if pipeline_changed or history_changed:
            self._sync_token_card()
        if settings.translation_color != previous.translation_color:
            self.history_box.tag_config("translation", foreground=settings.translation_color or "")
        if self._live_overlay is not None and (
            settings.translation_color != previous.translation_color
            or settings.overlay_font_scale != previous.overlay_font_scale
            or settings.overlay_bg_opacity != previous.overlay_bg_opacity
            or settings.overlay_text_outline != previous.overlay_text_outline
            or settings.overlay_idle_timeout_ms != previous.overlay_idle_timeout_ms
        ):
            self._apply_overlay_appearance(settings)
        self._update_area_label()
        if dual_hook_changed:
            self._sync_capture_widgets()
        if resume_live:
            self._start_live()

    def _apply_overlay_appearance(self, settings=None):
        if self._live_overlay is None:
            return
        settings = settings or self._ocr_settings
        self._live_overlay.set_appearance(
            color=settings.translation_color,
            font_scale=settings.overlay_font_scale,
            bg_opacity=settings.overlay_bg_opacity,
            text_outline=settings.overlay_text_outline,
        )
        set_idle_timeout = getattr(self._live_overlay, "set_idle_timeout", None)
        if callable(set_idle_timeout):
            set_idle_timeout(settings.overlay_idle_timeout_ms)

    def _apply_live_configuration(self, regions_changed):
        if self._live_session is None:
            return
        if regions_changed and self._once_region is not None:
            self._stop_live()
        desktop = self._live_capture_mode == "desktop"
        restart_capture = regions_changed and self._live_region is not None and (
            (self._ocr_settings.crop_count > 1 and not self._crop_regions())
            or (desktop and self._live_region != self._desktop_capture_region())
        )
        crops = self._session_crops()
        if restart_capture:
            self._stop_live()
        elif regions_changed and self._live_region is not None and crops != self._live_session_crops:
            self._live_overlay.clear()
            self._reset_live_history_dedup()
        self._configure_live_session(crops)
        if restart_capture:
            self._start_live()

    def _open_model_setup(self):
        if self._setup_open:
            return
        from core.setup.setup_catalog import build_setup_catalog
        from frontend.setup.model_manager import run_model_manager

        self._setup_open = True
        try:
            run_model_manager(build_setup_catalog(_ROOT, **_supported_kwargs(build_setup_catalog, lang=self.current_lang)),
                              parent=self, lang=self.current_lang,
                              prepare_change=self._prepare_setup_change)
        finally:
            self._setup_open = False

    def _on_rules_changed(self):
        self._update_area_label()
        settings = self._ocr_settings
        if settings.flow != FLOW_DIRECT:
            return
        if self._hook_session is not None:
            self._hook_session.configure_context(
                history_turns=settings.history_turns, rules=self._hook_dialogue_rules(settings),
            )
        elif self._live_session is not None and self._session_crops() != self._live_session_crops:
            self._apply_live_configuration(regions_changed=True)

    def _open_guide(self):
        if self._guide_window is not None and self._guide_window.winfo_exists():
            self._guide_window.lift()
            self._guide_window.focus_set()
            return
        window = GuideWindow(self, self.current_lang)
        self._guide_window = window
        if not self._exclude_auxiliary_window(window):
            self._guide_window = None

    def _prepare_setup_change(self):
        if (self._closing or self._live_region is not None or self._once_request_id is not None
                or self._hook_session is not None):
            return False
        self._close_live_session()
        if self._retired_live_sessions:
            if self.current_lang == "VI":
                return "Bộ chạy cũ đang đóng. Chờ một chút rồi thử lại."
            return "The previous runtime is shutting down. Wait a moment and try again."
        return True

    def post_ui(self, action):
        """Queue a UI action without entering Tcl from a worker or keyboard hook."""
        if not self._closing:
            self._ui_actions.put(action)

    def _notify_live_update(self):
        if self._closing or self._live_wakeup_pending:
            return
        self._live_wakeup_pending = True
        self.post_ui(self._flush_live_update)

    def _has_active_live_work(self) -> bool:
        return not self._closing and (
            getattr(self, "_live_region", None) is not None
            or getattr(self, "_once_region", None) is not None
            or getattr(self, "_once_request_id", None) is not None
            or getattr(self, "_hook_session", None) is not None
        )

    def _flush_live_update(self):
        self._live_wakeup_pending = False
        if not self._closing:
            self._flushed_live_in_tick = True
            self._poll_live()

    def _poll_activity(self):
        active = self._has_active_live_work()
        lease = getattr(self, "_timer_lease", None)
        if lease is not None:
            lease.set_active(active)
        self._poll_id = self.after(_ACTIVE_UI_POLL_MS if active else _IDLE_UI_POLL_MS, self._poll_activity)
        self._flushed_live_in_tick = False
        while not self._closing:
            try:
                action = self._ui_actions.get_nowait()
            except queue.Empty:
                break
            action()
        if not self._closing and not self._flushed_live_in_tick:
            self._poll_live()
        active_after = self._has_active_live_work()
        if lease is not None and active_after != active:
            lease.set_active(active_after)

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=0, minsize=196)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ── 1. SIDEBAR PANEL (Bên trái) ──────────────────────────────────────
        self.sidebar_frame = ctk.CTkFrame(self, width=196, fg_color="#181825", corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)

        # Thẻ theo dõi hệ thống gọn thay thế cụm Logo trùng tiêu đề cửa sổ
        self.system_card = ctk.CTkFrame(
            self.sidebar_frame, width=1, fg_color="#1e1e2e", corner_radius=8, border_width=1, border_color="#313244",
        )
        self.system_card.pack(padx=12, pady=(8, 6), fill="x")
        sys_head = ctk.CTkFrame(self.system_card, width=1, fg_color="transparent")
        sys_head.pack(fill="x", padx=7, pady=(4, 2))
        self.system_title = GlassLabel(
            sys_head, text=LANG_TEXTS[self.current_lang]["system_title"], height=16,
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"), text_color="#7f849c",
        )
        self.system_title.pack(side="left")
        self.btn_system_overlay = ctk.CTkButton(
            sys_head, text=LANG_TEXTS[self.current_lang]["system_overlay_btn"],
            width=48, height=16, corner_radius=4,
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
            fg_color="#313244", hover_color="#45475a", text_color="#cdd6f4",
            command=self.toggle_system_overlay,
        )
        self.btn_system_overlay.pack(side="right")
        self.btn_performance = ctk.CTkButton(
            sys_head, text=LANG_TEXTS[self.current_lang]["system_chart_btn"],
            width=48, height=16, corner_radius=4,
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
            fg_color="#313244", hover_color="#45475a", text_color="#cdd6f4",
            command=self.open_performance_window,
        )
        self.btn_performance.pack(side="right", padx=(0, 4))

        self._sys_bars: dict[str, ctk.CTkProgressBar] = {}
        self._sys_values: dict[str, ctk.CTkLabel] = {}
        label_font = ctk.CTkFont(family="Segoe UI", size=9, weight="bold")
        value_font = ctk.CTkFont(family="Consolas", size=9, weight="bold")
        for metric_key, metric_label in (("cpu", "CPU"), ("gpu", "GPU"), ("vram", "VRAM"), ("ram", "RAM")):
            row = ctk.CTkFrame(self.system_card, width=1, fg_color="transparent")
            row.pack(fill="x", padx=7, pady=1)
            row.grid_columnconfigure(1, weight=1)
            GlassLabel(
                row, text=metric_label, width=31, height=13, anchor="w", font=label_font, text_color=METRICS[metric_key],
            ).grid(row=0, column=0, sticky="w")
            bar = ctk.CTkProgressBar(row, width=40, height=4, fg_color="#38394e", progress_color="#a6e3a1")
            bar.set(0.0)
            bar.grid(row=0, column=1, sticky="ew", padx=(4, 4))
            val = GlassLabel(row, text="—", width=34, height=13, anchor="e", font=value_font, text_color="#7f849c")
            val.grid(row=0, column=2, sticky="e")
            self._sys_bars[metric_key] = bar
            self._sys_values[metric_key] = val

        ctk.CTkFrame(self.system_card, width=1, height=1, fg_color="#313244").pack(fill="x", padx=7, pady=(2, 2))
        speed_row = ctk.CTkFrame(self.system_card, width=1, fg_color="transparent")
        speed_row.pack(fill="x", padx=7, pady=(0, 4))
        self.system_speed_label = GlassLabel(
            speed_row, text=LANG_TEXTS[self.current_lang]["system_speed"], height=15,
            font=label_font, text_color=METRICS["tps"],
        )
        self.system_speed_label.pack(side="left")
        self.system_speed_value = GlassLabel(
            speed_row, text="—", height=15, anchor="e",
            font=ctk.CTkFont(family="Consolas", size=10, weight="bold"), text_color="#7f849c",
        )
        self.system_speed_value.pack(side="right")

        self.system_tooltip = ctk.CTkLabel(
            self, fg_color="#11111b", text_color="#cdd6f4", corner_radius=6,
            font=("Consolas", 10), padx=8, pady=5, justify="left",
        )
        for widget in (self.system_card, *self._sys_bars.values(), *self._sys_values.values(), self.system_speed_value):
            widget.bind("<Enter>", self._show_system_tooltip)
            widget.bind("<Leave>", self._hide_system_tooltip)

        # Nút chuyển đổi ngôn ngữ Việt - Anh
        self.lang_switch = ctk.CTkFrame(self.sidebar_frame, fg_color="transparent")
        self.lang_switch.pack(padx=15, pady=(0, 8), fill="x")
        self.lang_switch.grid_columnconfigure((0, 1), weight=1, uniform="lang_switch")
        lang_font = ctk.CTkFont(family="Segoe UI", size=11, weight="bold")
        self._lang_buttons: dict[str, ctk.CTkButton] = {}
        for col, code in enumerate(("VI", "EN")):
            button = ctk.CTkButton(
                self.lang_switch, text=code, width=0, height=28, corner_radius=6, font=lang_font,
                command=lambda lang=code: self._select_language(lang),
            )
            button.grid(row=0, column=col, sticky="ew", padx=(0, 3) if col == 0 else (3, 0))
            self._lang_buttons[code] = button
        self._sync_lang_switch()

        self.btn_scan = ctk.CTkButton(
            self.sidebar_frame,
            image=ctk.CTkImage(
                light_image=Image.open(os.path.join(ASSETS_DIR, "translate_icon_d.png")),
                dark_image=Image.open(os.path.join(ASSETS_DIR, "translate_icon_d.png")),
                size=(20, 20)
            ),
            compound="left",
            text=LANG_TEXTS[self.current_lang]["btn_live_start"],
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            fg_color="#a6e3a1",
            text_color="#11111b",
            hover_color="#94e2d5",
            height=38,
            command=self.trigger_scan,
        )
        self.btn_scan.pack(pady=(2, 6), padx=15, fill="x")

        self.btn_pick_game = ctk.CTkButton(
            self.sidebar_frame, text=LANG_TEXTS[self.current_lang]["btn_pick_game"],
            font=ctk.CTkFont(family="Segoe UI", size=12), height=32,
            fg_color="#313244", text_color="#cdd6f4", hover_color="#45475a",
            command=self._pick_hook_game,
        )

        self.btn_area = ctk.CTkButton(
            self.sidebar_frame,
            image=ctk.CTkImage(
                light_image=Image.open(os.path.join(ASSETS_DIR, "zone.png")),
                dark_image=Image.open(os.path.join(ASSETS_DIR, "zone.png")),
                size=(18, 18)
            ),
            compound="left",
            text=LANG_TEXTS[self.current_lang]["btn_area"],
            font=ctk.CTkFont(family="Segoe UI", size=12),
            fg_color="#313244",
            text_color="#cdd6f4",
            hover_color="#45475a",
            height=32,
            command=self.start_area_selection,
        )
        self.btn_area.pack(pady=5, padx=15, fill="x")
        with Image.open(ASSETS_DIR / "window-transparent.png") as asset:
            window_icon = ctk.CTkImage(asset.copy(), size=(18, 18))
        self.btn_pick_window = ctk.CTkButton(
            self.sidebar_frame, image=window_icon, compound="left", height=32,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            fg_color="#a6adc8", hover_color="#bac2de", text_color="#11111b",
            command=self._pick_live_window,
        )

        self.btn_clear = ctk.CTkButton(
            self.sidebar_frame,
            image=ctk.CTkImage(
                light_image=Image.open(os.path.join(ASSETS_DIR, "clear.png")),
                dark_image=Image.open(os.path.join(ASSETS_DIR, "clear.png")),
                size=(18, 18)
            ),
            compound="left",
            text=LANG_TEXTS[self.current_lang]["btn_clear"],
            font=ctk.CTkFont(family="Segoe UI", size=12),
            fg_color="#313244",
            text_color="#cdd6f4",
            hover_color="#45475a",
            height=32,
            command=self.clear_screen,
        )
        self.btn_clear.pack(pady=5, padx=15, fill="x")

        with Image.open(ASSETS_DIR / "settings.png") as asset:
            settings_icon = ctk.CTkImage(asset.copy(), size=(19, 19))
        self.btn_settings = ctk.CTkButton(
            self.sidebar_frame, image=settings_icon, compound="left",
            text=LANG_TEXTS[self.current_lang]["btn_settings"],
            font=ctk.CTkFont(family="Segoe UI", size=12),
            fg_color="#313244", text_color="#cdd6f4", hover_color="#45475a", height=32,
            command=self._open_ocr_settings,
        )
        self.btn_settings.pack(pady=5, padx=15, fill="x")
        with Image.open(ASSETS_DIR / "setup-transparent.png") as asset:
            setup_icon = ctk.CTkImage(asset.copy(), size=(19, 19))
        self.btn_setup = ctk.CTkButton(
            self.sidebar_frame, text=LANG_TEXTS[self.current_lang]["btn_setup"],
            image=setup_icon, compound="left",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            fg_color="#313244", text_color="#cdd6f4", hover_color="#45475a", height=32,
            command=self._open_model_setup,
        )
        self.btn_setup.pack(pady=5, padx=15, fill="x")

        with Image.open(ASSETS_DIR / "guide-transparent.png") as asset:
            guide_icon = ctk.CTkImage(asset.copy(), size=(19, 19))
        self.btn_guide = ctk.CTkButton(
            self.sidebar_frame, text=LANG_TEXTS[self.current_lang]["btn_guide"],
            image=guide_icon, compound="left",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            fg_color="#293752", text_color="#cdd6f4", hover_color="#34496a", height=32,
            command=self._open_guide,
        )
        self.btn_guide.pack(pady=5, padx=15, fill="x")

        self.btn_app_update = ctk.CTkButton(self.sidebar_frame, command=self._open_ocr_settings, height=28)
        self.btn_quit = ctk.CTkButton(
            self.sidebar_frame,
            image=ctk.CTkImage(
                light_image=Image.open(os.path.join(ASSETS_DIR, "close.png")),
                dark_image=Image.open(os.path.join(ASSETS_DIR, "close.png")),
                size=(16, 16)
            ),
            compound="left",
            text=LANG_TEXTS[self.current_lang]["btn_quit"],
            font=ctk.CTkFont(family="Segoe UI", size=11),
            fg_color="#f38ba8",
            text_color="#11111b",
            hover_color="#eba0ac",
            height=28,
            command=self.quit_all,
        )
        self.btn_quit.pack(side="bottom", pady=(6, 12), padx=15, fill="x")


        # ── 2. MAIN PANEL (Bên phải) ───────────────────────────────────────
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)

        self.live_capture_picker = ctk.CTkSegmentedButton(
            self.main_frame, command=self._on_live_capture_selected,
            font=ctk.CTkFont(family="Segoe UI", size=11), height=28,
        )
        self.live_capture_picker.pack(fill="x", pady=(0, 8))

        # Thẻ trạng thái & Tùy chọn nhanh
        self.top_row = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.top_row.pack(fill="x", pady=(0, 10))
        self.top_row.grid_columnconfigure((0, 1), weight=1, uniform="dashboard_cards")

        # Status Box
        self.status_card = ctk.CTkFrame(self.top_row, fg_color="#1e1e2e", corner_radius=8, border_width=1, border_color="#313244")
        self.status_card.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        
        self.card1_title = GlassLabel(
            self.status_card, text=LANG_TEXTS[self.current_lang]["status_title"], 
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#e1c6dd"
        )
        self.card1_title.pack(padx=12, pady=(8, 1), anchor="w")
        
        self.status_label = GlassLabel(
            self.status_card, text=LANG_TEXTS[self.current_lang]["status_ready"],
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            text_color="#a6e3a1", wraplength=125, justify="left",
        )
        self.status_label.pack(padx=12, pady=(0, 8), anchor="w")

        # Text Hook controls
        self.hook_card = ctk.CTkFrame(self.top_row, fg_color="#1e1e2e", corner_radius=8, border_width=1, border_color="#313244")
        self.hook_card.grid(row=0, column=1, sticky="nsew", padx=5)
        
        self.hook_title = GlassLabel(
            self.hook_card, text="Text Hook",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"), text_color="#e1c6dd"
        )
        self.hook_title.pack(padx=12, pady=(8, 3), anchor="w")

        self.hook_switch = ctk.CTkSwitch(
            self.hook_card, text=LANG_TEXTS[self.current_lang]["hook_off"],
            command=self._toggle_text_hook,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            progress_color="#89b4fa"
        )
        self.hook_switch.pack(padx=12, pady=(0, 8), anchor="w")

        self.token_card = ctk.CTkFrame(
            self.top_row, fg_color="#1e1e2e", corner_radius=8, border_width=1, border_color="#313244",
        )
        self.token_card.grid(row=0, column=2, sticky="nsew", padx=(5, 0))
        caption = ctk.CTkFrame(self.token_card, fg_color="transparent")
        caption.pack(fill="x", padx=12, pady=(7, 0))
        GlassLabel(caption, text="TOKEN", font=("Segoe UI", 10, "bold"), text_color="#7f849c").pack(side="left")
        self.token_percent = GlassLabel(caption, font=("Segoe UI", 12, "bold"))
        self.token_percent.pack(side="right")
        self.token_bar = ctk.CTkProgressBar(self.token_card, height=6, fg_color="#38394e")
        self.token_bar.pack(fill="x", padx=12, pady=(0, 3))
        self.btn_clear_context = ctk.CTkButton(
            self.token_card, height=22, font=("Segoe UI", 11),
            command=self._clear_crop_context,
        )
        self.token_tooltip = ctk.CTkLabel(
            self.main_frame, fg_color="#11111b", text_color="#cdd6f4", corner_radius=5,
            font=("Segoe UI", 11), padx=9, pady=4, height=24,
        )
        for widget in (self.token_bar, self.token_percent):
            widget.bind("<Enter>", self._show_token_tooltip)
            widget.bind("<Leave>", self._hide_token_tooltip)
        self._sync_token_card()

        # Thẻ thông tin vùng quét
        self.area_card = ctk.CTkFrame(self.main_frame, fg_color="#1e1e2e", corner_radius=8, border_width=1, border_color="#313244")
        self.area_card.pack(fill="x", pady=5)
        
        self.area_info = GlassLabel(
            self.area_card, text=LANG_TEXTS[self.current_lang]["area_fullscreen"], 
            font=ctk.CTkFont(family="Consolas", size=11), text_color="#a6adc8"
        )
        self.btn_fullscreen = ctk.CTkButton(
            self.area_card, text=LANG_TEXTS[self.current_lang]["btn_fullscreen"],
            command=self._reset_area, width=100, height=25,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            fg_color="#313244", hover_color="#45475a",
        )
        self.btn_fullscreen.pack(side="right", padx=(0, 8), pady=4)
        self.btn_preview_regions = ctk.CTkButton(
            self.area_card, width=100, height=25, font=("Segoe UI", 11),
            command=lambda: self.start_area_selection(preview=True),
        )
        self.btn_preview_regions.pack(side="right", padx=(0, 6), pady=4)
        self.area_info.pack(side="left", padx=12, pady=6)
        self.crop_panel = ctk.CTkFrame(self.main_frame, fg_color="#1e1e2e")
        self.crop_panel.pack(fill="x", pady=4)

        self.hook_stream_card = ctk.CTkFrame(
            self.main_frame, fg_color="#1e1e2e", corner_radius=8, border_width=1, border_color="#313244",
        )
        stream_controls = ctk.CTkFrame(self.hook_stream_card, fg_color="transparent")
        stream_controls.pack(fill="x", padx=10, pady=(7, 0))
        self.btn_pick_running_game = ctk.CTkButton(
            stream_controls, width=124, height=27, font=("Segoe UI", 11), fg_color="#313244",
            command=self._pick_running_hook_game,
        )
        self.btn_pick_running_game.pack(side="left", padx=(0, 5))
        self.btn_use_hook_stream = ctk.CTkButton(
            stream_controls, width=108, height=27, font=("Segoe UI", 11), command=self._use_hook_stream,
        )
        self.btn_use_hook_stream.pack(side="right", padx=(5, 0))
        self.hook_stream_picker = ctk.CTkOptionMenu(
            stream_controls, width=124, height=27, font=("Segoe UI", 11), dynamic_resizing=False,
            command=self._preview_hook_stream, values=[], state="disabled",
        )
        self.hook_stream_picker.pack(side="left", fill="x", expand=True)
        self._hook_secondary_row = ctk.CTkFrame(self.hook_stream_card, fg_color="transparent")
        self.hook_secondary_stream_picker = ctk.CTkOptionMenu(
            self._hook_secondary_row, height=26, font=("Segoe UI", 11), dynamic_resizing=False,
            command=self._select_hook_secondary_stream, values=[], state="disabled",
        )
        self.hook_secondary_stream_picker.pack(fill="x", expand=True)
        stream_aux_controls = ctk.CTkFrame(self.hook_stream_card, fg_color="transparent")
        self._hook_aux_row = stream_aux_controls
        stream_aux_controls.pack(fill="x", padx=10, pady=(4, 0))
        self.hook_speaker_picker = ctk.CTkOptionMenu(
            stream_aux_controls, width=180, height=26, font=("Segoe UI", 11), dynamic_resizing=False,
            command=self._select_hook_speaker_stream, values=[], state="disabled",
        )
        self.hook_speaker_picker.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.btn_discover_hook = ctk.CTkButton(
            stream_aux_controls, width=124, height=26, font=("Segoe UI", 11), fg_color="#313244",
            hover_color="#45475a", text=LANG_TEXTS[self.current_lang]["hook_discover_ocr"],
            command=self._trigger_hook_ocr_discovery, state="disabled",
        )
        self.btn_discover_hook.pack(side="right")
        self.hook_stream_preview = GlassLabel(
            self.hook_stream_card, anchor="w", justify="left", height=25,
            wraplength=395, font=("Segoe UI", 11), text_color="#a6adc8",
        )
        self.hook_stream_preview.pack(fill="x", padx=10, pady=(2, 6))

        # ── KHU VỰC BẢNG ĐỐI CHIẾU CÂU DỊCH (Translation History) ────────────
        self.history_card = ctk.CTkFrame(self.main_frame, fg_color="#1e1e2e", corner_radius=8, border_width=1, border_color="#313244")
        self.history_card.pack(fill="both", expand=True, pady=(10, 5))

        self.history_title = GlassLabel(
            self.history_card, text=LANG_TEXTS[self.current_lang]["history_title"], 
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"), text_color="#89b4fa"
        )
        self.history_title.pack(padx=15, pady=(10, 5), anchor="w")

        # Bảng Textbox hiển thị log
        self.history_box = ctk.CTkTextbox(
            self.history_card, 
            fg_color="#11111b",
            text_color="#cdd6f4",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            wrap="word",
            corner_radius=6
        )
        self.history_box.pack(fill="both", expand=True, padx=15, pady=(0, 15))
        self.history_box.tag_config("translation", foreground=self._ocr_settings.translation_color or "")
        self.history_box.configure(state="disabled")

        self._theme = Backdrop(self, controls=True)
        for surface in (self, self.main_frame, self.top_row):
            self._theme.add(surface, 0.38)
        self._theme.add(self.sidebar_frame, 0.46)
        for card in (self.system_card, self.status_card, self.hook_card, self.token_card,
                     self.area_card, self.crop_panel, self.hook_stream_card, self.history_card):
            self._theme.add(card, 0.86)
        self.history_box.configure(fg_color="#1b142c")
        self._empty_history = tk.Canvas(self.history_box, highlightthickness=0, bg="#1b142c")
        self._empty_history.place(x=0, y=0, relwidth=1, relheight=1)
        self._theme.add(self._empty_history, 0.57)

    def _sync_token_card(self):
        if self._ocr_settings.flow == FLOW_DIRECT and self._ocr_settings.history_turns:
            self.btn_clear_context.pack(fill="x", padx=12, pady=(0, 6))
        else:
            self.btn_clear_context.pack_forget()
        if self._ocr_settings.flow == FLOW_DIRECT:
            self.top_row.grid_columnconfigure(2, weight=1, uniform="dashboard_cards")
            self.hook_card.grid_configure(padx=5)
            self.token_card.grid()
            self._update_token_meter(self._token_count)
        else:
            self._hide_token_tooltip()
            self.token_card.grid_remove()
            self.top_row.grid_columnconfigure(2, weight=0, uniform="")
            self.hook_card.grid_configure(padx=(5, 0))

    def _update_token_meter(self, count):
        self._token_count = count
        if self._ocr_settings.flow != FLOW_DIRECT:
            return
        limit = self._active_qwen_context
        percent = count * 100 // limit
        color = "#f38ba8" if percent >= 80 else "#a6e3a1"
        self.token_bar.configure(progress_color=color)
        self.token_bar.set(min(1.0, count / limit))
        self.token_percent.configure(text=f"{min(percent, 100)}%", text_color=color)
        self._refresh_token_tooltip()

    def _refresh_token_tooltip(self):
        session = self._hook_session or self._live_session
        engine = getattr(getattr(session, "_models", None), "last_qwen_engine", None)
        suffix = {
            "cpp-eagle3": " · C++ EAGLE 3",
            "cpp": " · C++",
            "cpp-cuda-eagle3": " · C++ CUDA EAGLE 3",
            "cpp-cuda": " · C++ CUDA",
            "http": " · HTTP",
        }.get(engine, "")
        self.token_tooltip.configure(text=f"{self._token_count}/{self._active_qwen_context} token{suffix}")

    def _show_token_tooltip(self, _event=None):
        self._refresh_token_tooltip()
        self.token_tooltip.place(in_=self.token_card, relx=1, y=-3, anchor="se")
        self.token_tooltip.lift()

    def _hide_token_tooltip(self, _event=None):
        self.token_tooltip.place_forget()

    def _show_system_tooltip(self, _event=None):
        self.system_tooltip.configure(text=self._format_system_tooltip())
        self.system_tooltip.place(in_=self.system_card, relx=1.0, rely=0.0, x=6, y=0, anchor="nw")
        self.system_tooltip.lift()

    def _hide_system_tooltip(self, _event=None):
        self.system_tooltip.place_forget()

    def _format_system_tooltip(self) -> str:
        snap = self._system_snapshot
        cpu = f"{snap.cpu_percent:.0f}%" if snap.cpu_percent is not None else "—"
        gpu = f"{snap.gpu_percent:.0f}%" if snap.gpu_percent is not None else "—"
        vram = (
            f"{snap.vram_used_gb:.2f} / {snap.vram_total_gb:.2f} GB ({snap.vram_percent:.0f}%)"
            if snap.vram_used_gb is not None and snap.vram_total_gb is not None and snap.vram_percent is not None
            else "—"
        )
        ram = (
            f"{snap.ram_used_gb:.1f} / {snap.ram_total_gb:.1f} GB ({snap.ram_percent:.0f}%)"
            if snap.ram_used_gb is not None and snap.ram_total_gb is not None and snap.ram_percent is not None
            else "—"
        )
        if self._tokens_per_second is not None and self._tokens_per_second > 0:
            speed = f"{self._tokens_per_second:.1f} tok/s"
            if self._last_latency_ms is not None:
                speed += f" ({self._last_latency_ms:.0f} ms)"
        elif self._last_latency_ms is not None:
            speed = f"{self._last_latency_ms:.0f} ms"
        else:
            speed = "—"
        return f"CPU: {cpu}  ·  GPU: {gpu}\nVRAM: {vram}\nRAM: {ram}\nToken/s: {speed}"

    def _apply_system_snapshot(self, snap: SystemSnapshot) -> None:
        self._system_snapshot = snap

        def _set_row(key: str, percent: float | None, text: str) -> None:
            color = _metric_color(percent)
            self._sys_bars[key].configure(progress_color=color)
            self._sys_bars[key].set(0.0 if percent is None else min(1.0, max(0.0, percent / 100.0)))
            self._sys_values[key].configure(text=text, text_color=INK if percent is not None else "#a99abb")

        def _fmt_gb(gb: float | None) -> str:
            if gb is None:
                return "—"
            return f"{gb:.0f}G" if gb >= 100 else f"{gb:.1f}G"

        _set_row("cpu", snap.cpu_percent, f"{snap.cpu_percent:.0f}%" if snap.cpu_percent is not None else "—")
        _set_row("gpu", snap.gpu_percent, f"{snap.gpu_percent:.0f}%" if snap.gpu_percent is not None else "—")
        _set_row("vram", snap.vram_percent, _fmt_gb(snap.vram_used_gb))
        _set_row("ram", snap.ram_percent, _fmt_gb(snap.ram_used_gb))
        if self._system_overlay is not None and self._system_overlay.winfo_exists():
            self._system_overlay.update_metrics(snap, self._tokens_per_second, self._last_latency_ms)
        self._performance_history.add_system(snap)
        self._refresh_performance_window()

    def _update_speed_meter(self, tokens_per_second: float | None, latency_ms: float | None = None) -> None:
        valid_tps = (
            float(tokens_per_second)
            if isinstance(tokens_per_second, (int, float)) and not isinstance(tokens_per_second, bool) and tokens_per_second > 0
            else None
        )
        valid_lat = (
            float(latency_ms)
            if isinstance(latency_ms, (int, float)) and not isinstance(latency_ms, bool) and latency_ms >= 0
            else None
        )
        self._tokens_per_second = valid_tps
        self._last_latency_ms = valid_lat
        if valid_tps is not None:
            self.system_speed_value.configure(text=f"{valid_tps:.1f} t/s", text_color=INK)
        elif valid_lat is not None:
            self.system_speed_value.configure(text=_format_latency(valid_lat), text_color=_latency_color(valid_lat))
        else:
            self.system_speed_value.configure(text="—", text_color="#7f849c")
        if self._system_overlay is not None and self._system_overlay.winfo_exists():
            self._system_overlay.update_metrics(self._system_snapshot, self._tokens_per_second, self._last_latency_ms)

    def _poll_system_metrics(self) -> None:
        if self._closing or "_sys_bars" not in self.__dict__:
            return
        self._system_poll_id = None
        overlay_active = (self._system_overlay is not None and self._system_overlay.winfo_exists()) or (
            self._performance_window is not None and self._performance_window.winfo_exists()
        )
        try:
            window_visible = self.state() != "withdrawn"
        except Exception:
            window_visible = False
        if overlay_active or window_visible:
            try:
                snap = self._system_monitor.sample()
            except Exception:
                snap = SystemSnapshot()
            self._apply_system_snapshot(snap)
        if not self._closing:
            self._system_poll_id = self.after(1000, self._poll_system_metrics)

    def _set_system_overlay_position(self, position: tuple[int, int]) -> None:
        self._system_overlay_pos = (int(position[0]), int(position[1]))
        if self.floating_widget is not None and self.floating_widget.winfo_exists() and self.floating_widget.is_docked:
            self._sync_floating_dock()

    def _move_docked_overlay(self, floating_x: int, floating_y: int) -> None:
        overlay = self._system_overlay
        if overlay is None or not overlay.winfo_exists():
            return
        nx = int(floating_x)
        ny = int(floating_y) - self._floating_dock_offset_y
        self._system_overlay_pos = (nx, ny)
        overlay.move_to(nx, ny)
        self._sync_floating_dock(preserve_side=True)

    def _sync_floating_dock(self, *, keep_current_pos: bool = False, preserve_side: bool = False) -> None:
        floating = self.floating_widget
        if floating is None or not floating.winfo_exists():
            return
        overlay = self._system_overlay
        if overlay is not None and overlay.winfo_exists():
            overlay.update_idletasks()
            ox, oy = self._system_overlay_pos
            oh = max(overlay.winfo_height(), overlay.winfo_reqheight(), 26)
            dock_h = FloatingWidget._DOCKED_SIZE[1]
            if preserve_side:
                offset_y = self._floating_dock_offset_y
            else:
                try:
                    screen_h = self.winfo_screenheight()
                except Exception:
                    screen_h = 1080
                below_offset = oh + 1
                if oy + below_offset + dock_h > screen_h - 44:
                    offset_y = -(dock_h + 1)
                else:
                    offset_y = below_offset
                self._floating_dock_offset_y = offset_y
            dock_y = max(0, oy + offset_y) if offset_y < 0 else oy + offset_y
            floating.set_docked(True, x=ox, y=dock_y, on_drag=self._move_docked_overlay)
        else:
            floating.set_docked(False, keep_position=keep_current_pos)

    def _sync_system_overlay_button(self) -> None:
        active = self._system_overlay is not None and self._system_overlay.winfo_exists()
        self.btn_system_overlay.configure(
            fg_color="#89b4fa" if active else "#313244",
            hover_color="#b4befe" if active else "#45475a",
            text_color="#11111b" if active else "#cdd6f4",
        )

    def _refresh_performance_window(self) -> None:
        window = self._performance_window
        if window is not None and window.winfo_exists():
            window.refresh()

    def _performance_source(self) -> str:
        if self._hook_session is not None:
            return "Text Hook"
        settings = self._ocr_settings
        return "Vision" if settings.flow == FLOW_DIRECT and settings.qwen_vision else "OCR"

    def _record_performance_event(self, tokens_per_second: float | None, latency_ms: float | None) -> None:
        # Completed renders may repeat the same session metrics (e.g. Text Hook resize); count each result once.
        event = (tokens_per_second, latency_ms)
        if event == self._last_performance_event:
            return
        self._last_performance_event = event
        self._performance_history.add_translation(tokens_per_second, latency_ms, self._performance_source())
        self._refresh_performance_window()

    def _forget_performance_window(self) -> None:
        window = self._performance_window
        if window is not None and window in self._excluded_controls:
            self._excluded_controls.remove(window)
        self._performance_window = None

    def open_performance_window(self) -> PerformanceWindow | None:
        window = self._performance_window
        if window is not None and window.winfo_exists():
            window.deiconify()
            window.lift()
            window.focus_force()
            return window
        window = PerformanceWindow(
            self, self._performance_history, self.current_lang, on_close=self._forget_performance_window,
        )
        self._performance_window = window
        if not self._exclude_auxiliary_window(window):
            self._performance_window = None
            return None
        return window

    def toggle_system_overlay(self) -> None:
        if self._system_overlay is not None and self._system_overlay.winfo_exists():
            if self._system_overlay in self._excluded_controls:
                self._excluded_controls.remove(self._system_overlay)
            self._system_overlay.destroy()
            self._system_overlay = None
            floating_visible = (
                self.floating_widget is not None
                and self.floating_widget.winfo_exists()
                and self.floating_widget.state() == "normal"
            )
            self._sync_floating_dock(keep_current_pos=floating_visible)
            self._sync_system_overlay_button()
            return
        self._system_overlay = SystemOverlayWindow(
            self,
            position=self._system_overlay_pos,
            on_close=self.toggle_system_overlay,
            on_move=self._set_system_overlay_position,
        )
        self._system_overlay.update_metrics(self._system_snapshot, self._tokens_per_second, self._last_latency_ms)
        if not self._exclude_auxiliary_window(self._system_overlay):
            self._system_overlay = None
        else:
            self._sync_floating_dock()
        self._sync_system_overlay_button()

    @staticmethod
    def _crop_screen_region(crop, source):
        left, top, right, bottom = crop.box(*source[2:])
        return source[0] + left, source[1] + top, right - left, bottom - top

    def start_area_selection(self, crop_index=None, *, preview=False, speaker=False, on_picker_state=None):
        if self._picker is not None or self.hook_switch.get():
            return
        if speaker and not self._ocr_settings.uses_game_dictionary:
            return
        count = self._ocr_settings.crop_count
        indices = [crop_index] if crop_index is not None else list(range(count))
        crop_preview = self._crop_regions() if preview else ()
        if preview and not crop_preview:
            return
        target = self._live_window if self._live_capture_mode == "window" else None
        if self._live_capture_mode == "window" and target is None:
            self._set_status("status_pick_window", "#f9e2af")
            return
        bounds = None
        if target is not None:
            try:
                bounds = target.bounds()
                if bounds is None:
                    self._set_status("status_restore_window", "#f9e2af")
                    return
                if not target.is_foreground():
                    target.activate()
            except (OSError, RuntimeError, Win32Error) as error:
                if bounds is None:
                    self._set_status("status_live_error", "#f38ba8", str(error))
                else:
                    self._set_status("status_focus_window", "#f9e2af")
                return
        source = bounds or self.desktop_region()
        parent_crop = dict(self._crop_regions()).get(crop_index)
        if speaker:
            if parent_crop is None:
                if count != 1 or crop_index != 0:
                    return
                parent_crop = (
                    WindowCrop(0, 0, 1, 1) if bounds is not None
                    else WindowCrop.from_selection(self.fullscreen_region(), source)
                )
            picker_bounds = self._crop_screen_region(parent_crop, source)
        else:
            picker_bounds = bounds if bounds is not None else source
        was_live = self._live_region is not None
        dashboard_visible = self.state() == "normal"
        if (was_live or self._once_region is not None) and not preview:
            self._stop_live(reset_context=False)
        if on_picker_state is not None:
            on_picker_state(True)
        if dashboard_visible:
            self.withdraw()
        if self.floating_widget:
            self.floating_widget.withdraw()

        selections = []

        def finish(region):
            self._picker = None
            if self._closing:
                return
            if speaker and region is not None:
                speaker_box = WindowCrop.from_selection(region, picker_bounds)
                self._store_speaker_box(crop_index, parent_crop, speaker_box)
            elif not preview and region is not None:
                selections.append((indices[len(selections)], region))
                if len(selections) < len(indices):
                    pick_next()
                    return
                for index, selection in selections:
                    if index == 0 and bounds is None:
                        self._set_area(selection)
                    else:
                        crop = WindowCrop.from_selection(selection, source)
                        if index == 0:
                            self._live_window_crop = crop
                        else:
                            self._extra_crops[self._live_capture_mode][index] = crop
            if not preview and region is not None:
                self._configure_live_session()
                self._update_area_label()
                self._persist_game_layout()
            if dashboard_visible:
                self.restore_dashboard()
            elif self.floating_widget:
                self.floating_widget.deiconify()
                self._sync_floating_dock()
            if on_picker_state is not None:
                on_picker_state(False)
            if was_live and not preview:
                self._start_live(reset_context=region is not None)

        texts = LANG_TEXTS[self.current_lang]
        def pick_next():
            prompt = texts["pick_area"]
            if speaker:
                prompt = "Đánh dấu ô tên người nói" if self.current_lang == "VI" else "Mark the speaker name box"
            elif count > 1:
                prompt = f"Crop {indices[len(selections)] + 1} · {prompt}"
            try:
                self._picker = RegionPicker(self, finish, prompt, texts["btn_cancel"], region=picker_bounds)
            except (OSError, RuntimeError, Win32Error) as error:
                finish(None)
                self._set_status("status_live_error", "#f38ba8", str(error))

        if preview:
            try:
                self._picker = RegionPicker(
                    self, finish, "Vùng đang chọn" if self.current_lang == "VI" else "Selected regions",
                    "Đóng" if self.current_lang == "VI" else "Close", region=bounds or source,
                    preview=tuple((index + 1, crop) for index, crop in crop_preview),
                    exclude_from_capture=(was_live or self._once_request_id is not None) and target is None,
                    speaker_label="Ô tên" if self.current_lang == "VI" else "Speaker",
                )
            except (OSError, RuntimeError, Win32Error) as error:
                finish(None)
                self._set_status("status_live_error", "#f38ba8", str(error))
        else:
            pick_next()

    def _pick_live_window(self):
        self._open_window_picker("btn_pick_window", self._select_live_window)

    def _open_window_picker(self, title_key, select):
        texts = LANG_TEXTS[self.current_lang]
        try:
            windows = list_windows(os.getpid())
        except (OSError, Win32Error) as error:
            self._set_status("status_live_error", "#f38ba8", str(error))
            return
        if not windows:
            self._set_status("status_no_windows", "#f9e2af")
            return

        self.restore_dashboard()
        picker = ctk.CTkToplevel(self)
        self._picker = picker
        picker.title(texts[title_key])
        picker.iconbitmap(str(APP_ICON_PATH))
        picker.geometry("460x340")
        picker.transient(self)
        picker.attributes("-topmost", True)
        rows = ctk.CTkScrollableFrame(picker)
        rows.pack(fill="both", expand=True, padx=12, pady=12)

        def finish(target=None):
            self._picker = None
            picker.destroy()
            if target is not None:
                select(target)

        for target in windows:
            title = target.title if len(target.title) <= 55 else target.title[:54] + "…"
            ctk.CTkButton(rows, text=f"{title}  [{target.pid}]", anchor="w",
                          command=lambda item=target: finish(item)).pack(fill="x", pady=3)
        picker.protocol("WM_DELETE_WINDOW", finish)
        picker.update_idletasks()
        picker.grab_set()
        picker.focus_set()

    def _select_live_window(self, target):
        if self._live_window != target:
            self._close_live_session()
            if target is not None and type(getattr(target, "pid", None)) is int:
                self._window_dictionary_id = window_game_id(target.pid)
            else:
                self._window_dictionary_id = None
            self._restore_game_layout("window", self._window_dictionary_id)
        self._live_window = target
        self._update_area_label()
        self._set_status("status_ready", "#a6e3a1")

    def _on_live_capture_selected(self, label):
        texts = LANG_TEXTS[self.current_lang]
        for mode in ("desktop", "window", "once"):
            if label == texts[f"live_capture_{mode}"]:
                self._set_live_capture_mode(mode)
                return

    def _set_live_capture_mode(self, mode):
        if (self.hook_switch.get() or self._live_region is not None or self._once_request_id is not None
                or self._picker is not None):
            self._sync_capture_widgets()
            return
        if mode != "once" and self._once_mode and self._once_region is not None:
            self._stop_live()
        once_changed = (mode == "once") != self._once_mode
        self._once_mode = mode == "once"
        mode_changed = not self._once_mode and mode != self._live_capture_mode
        if mode_changed:
            self._close_live_session()
            self._live_capture_mode = mode
        if once_changed or mode_changed:
            self._reset_live_history_dedup()
        self._sync_capture_widgets()
        self._update_area_label()
        self._set_status("status_ready", "#a6e3a1")

    def _sub_logo_text(self, lang_code=None):
        lang = lang_code or self.current_lang
        return f"{LANG_TEXTS[lang]['sub_logo']} · v{self._app_version}"

    def _select_language(self, lang_code: str) -> None:
        if lang_code != self.current_lang:
            self._change_language(lang_code)

    def _sync_lang_switch(self) -> None:
        for code, button in self._lang_buttons.items():
            active = code == self.current_lang
            button.configure(
                fg_color="#89b4fa" if active else "#313244",
                hover_color="#b4befe" if active else "#45475a",
                text_color="#11111b" if active else "#cdd6f4",
            )

    def _change_language(self, lang_code):
        """Hàm thay đổi ngôn ngữ giao diện chính và đồng bộ hóa các nhãn."""
        self.current_lang = lang_code
        self._sync_lang_switch()
        texts = LANG_TEXTS[lang_code]

        self.system_title.configure(text=texts["system_title"])
        self.btn_system_overlay.configure(text=texts["system_overlay_btn"])
        self.btn_performance.configure(text=texts["system_chart_btn"])
        if self._performance_window is not None and self._performance_window.winfo_exists():
            self._performance_window.set_language(lang_code)
        self.system_speed_label.configure(text=texts["system_speed"])
        self.btn_area.configure(text=texts["btn_area"])
        self.btn_clear.configure(text=texts["btn_clear"])
        self.btn_settings.configure(text=texts["btn_settings"])
        self.btn_setup.configure(text=texts["btn_setup"])
        self.btn_guide.configure(text=texts["btn_guide"])
        self.btn_quit.configure(text=texts["btn_quit"])
        self._show_update_notice()
        self.btn_fullscreen.configure(text=texts["btn_fullscreen"])

        self.card1_title.configure(text=texts["status_title"])
        self.history_title.configure(text=texts["history_title"])

        self._sync_capture_widgets()
        self._update_area_label()
        self._set_status(*self._status)

    def add_history_log(self, original: str, translated: str):
        """Hàm cập nhật câu gốc và câu dịch lên bảng đối chiếu."""
        if not original.strip():
            return
        
        if self._empty_history is not None:
            self._empty_history.destroy()
            self._empty_history = None
        self.history_box.configure(state="normal")
        label_orig = LANG_TEXTS[self.current_lang]["history_orig"]
        label_trans = LANG_TEXTS[self.current_lang]["history_trans"]

        self.history_box.insert("end", f"{label_orig}: {original.strip()}\n")
        self.history_box.insert("end", f"{label_trans}: ")
        self.history_box.insert("end", translated.strip(), "translation")
        self.history_box.insert("end", "\n──────────────────────\n")
        self.history_box.see("end")
        self.history_box.configure(state="disabled")

    def _on_minimize(self, event):
        if event.widget == self and self.state() == "iconic":
            if self.floating_widget is None:
                self.floating_widget = FloatingWidget(self)
            else:
                self.floating_widget.deiconify()
            self._sync_floating_dock()
            if (self._live_region is not None or self._once_request_id is not None) and (
                self._live_capture_mode == "desktop"
            ):
                try:
                    self._exclude_control(self.floating_widget)
                except RuntimeError as error:
                    self._abort_live(error)
            self._sync_capture_widgets()

    def restore_dashboard(self):
        self.deiconify()

    def _on_restore(self, event):
        if event.widget != self or self.state() != "normal":
            return
        if self.floating_widget:
            self.floating_widget.withdraw()
        if (self._live_region is not None or self._once_request_id is not None) and (
            self._live_capture_mode == "desktop"
        ):
            try:
                self._exclude_control(self)
            except RuntimeError as error:
                self._abort_live(error)

    def _set_status(self, key, color_hex, detail=""):
        self._status = (key, color_hex, detail)
        display_text = LANG_TEXTS[self.current_lang].get(key, key)
        if detail:
            display_text = f"{display_text}\n{' '.join(detail.split())[:230]}"
        self.status_label.configure(text=display_text, text_color=color_hex)
        if self.floating_widget:
            self.floating_widget.update_status(display_text.splitlines()[0], color_hex)

    @staticmethod
    def fullscreen_region():
        return primary_screen_region()

    @staticmethod
    def desktop_region():
        return virtual_screen_region()

    def _update_area_label(self):
        regions = dict(self._crop_regions())
        self._refresh_crop_panel(regions)
        area = self._desktop_area
        texts = LANG_TEXTS[self.current_lang]
        vi = self.current_lang == "VI"
        region_state = "normal" if regions else "disabled"
        self.btn_preview_regions.configure(text="Xem vùng" if vi else "View regions", state=region_state)
        self.btn_clear_context.configure(text="Xóa ngữ cảnh" if vi else "Clear context")
        reset_all = None
        if self._ocr_settings.crop_count > 1:
            reset_all = "Xóa vùng" if vi else "Clear regions"
        if self._live_capture_mode == "window":
            title = self._live_window.title if self._live_window else texts["status_pick_window"]
            label = title if len(title) <= 28 else title[:27] + "…"
            if self._live_window_crop is not None:
                label = f"{label} · {texts['window_crop_set']}"
            self.area_info.configure(text=label)
            self.btn_fullscreen.configure(
                text=reset_all or texts["btn_whole_window"],
                state=region_state,
            )
            return
        label = texts["area_fullscreen"]
        if area is not None:
            x, y, width, height = area
            label = f"{texts['area_prefix']}: {width}×{height} ({x}, {y})"
        self.area_info.configure(text=label)
        self.btn_fullscreen.configure(
            text=reset_all or texts["btn_fullscreen"], state=region_state,
        )

    def _crop_regions(self):
        mode = self._live_capture_mode
        regions = dict(self._extra_crops[mode])
        if mode == "window" and self._live_window_crop is not None:
            regions[0] = self._live_window_crop
        elif mode == "desktop" and (self._desktop_area is not None or self._desktop_speaker_box is not None):
            source = self.desktop_region()
            crop = WindowCrop.from_selection(self._desktop_area or self.fullscreen_region(), source)
            regions[0] = replace(crop, speaker_box=self._desktop_speaker_box)
        return tuple(sorted((index, crop) for index, crop in regions.items()
                            if index < self._ocr_settings.crop_count))

    def _refresh_crop_panel(self, regions):
        for widget in self.crop_panel.winfo_children():
            widget.destroy()
        vi = self.current_lang == "VI"
        settings = self._ocr_settings
        direct = settings.flow == FLOW_DIRECT
        inherit = "Chỉ dùng quy tắc chung" if vi else "Use shared rule only"
        if direct:
            GlassLabel(
                self.crop_panel, text="Quy tắc riêng từng vùng" if vi else "Per-region rules",
                height=20, font=("Segoe UI", 12, "bold"), anchor="w",
            ).pack(fill="x", padx=8, pady=(3, 0))
            note = (
                "Quy tắc riêng bổ sung cho quy tắc chung và được ưu tiên nếu có mâu thuẫn." if vi
                else "Per-region rules supplement the shared rule and take priority if they conflict."
            )
            GlassLabel(
                self.crop_panel, text=note, height=16, font=("Segoe UI", 11), text_color="#bac2de",
                anchor="w", justify="left", wraplength=410,
            ).pack(fill="x", padx=8, pady=(0, 3))
        slots = {inherit: ""}
        for rule in load_rule_slots(_ROOT) if direct else ():
            label = rule.name if rule.name not in slots else f"{rule.name} ({rule.id[-6:]})"
            slots[label] = rule.id
        slot_labels = {value: label for label, value in slots.items()}
        for index in range(settings.crop_count):
            row = ctk.CTkFrame(self.crop_panel, fg_color="transparent")
            row.pack(fill="x", padx=8, pady=2)
            select = ctk.CTkButton(
                row, text=f"Crop {index + 1}{' ✓' if index in regions else ''}", width=78, height=25,
                command=lambda i=index: self.start_area_selection(i),
            )
            select.pack(side="left")
            if direct:
                rule = ctk.CTkOptionMenu(
                    row, values=list(slots), width=115, height=25,
                    command=lambda label, i=index: self._save_crop_rule(i, slots[label]),
                )
                rule.set(slot_labels.get(settings.crop_rule_slots[index], inherit))
                rule.pack(side="left", fill="x", expand=True, padx=(6, 0))

    def _store_speaker_box(self, index, crop, speaker_box):
        if index == 0 and self._live_capture_mode == "desktop":
            self._desktop_speaker_box = speaker_box
        elif index == 0:
            self._live_window_crop = replace(crop, speaker_box=speaker_box)
        else:
            self._extra_crops[self._live_capture_mode][index] = replace(crop, speaker_box=speaker_box)

    def _clear_speaker_box(self, index, crop):
        self._store_speaker_box(index, crop, None)
        self._apply_live_configuration(regions_changed=True)
        self._update_area_label()
        self._persist_game_layout()

    def _save_crop_rule(self, index, value):
        slots = list(self._ocr_settings.crop_rule_slots)
        if slots[index] == value:
            return
        slots[index] = value
        settings = replace(self._ocr_settings, crop_rule_slots=tuple(slots))
        try:
            settings.save(_ROOT)
        except OSError as error:
            self._set_status("status_live_error", "#f38ba8", str(error))
            self._refresh_crop_panel(dict(self._crop_regions()))
            return
        self._apply_ocr_settings(settings)

    def _clear_crop_context(self):
        if self._hook_session is not None:
            self._hook_session.clear_context()
            self._reset_hook_subtitle()
        elif self._live_session is not None:
            self._live_session.clear_context()
            self._recent_live_history.clear()
            self._last_canon_pairs.clear()

    def _reset_area(self):
        window_mode = self._live_capture_mode == "window"
        primary_crop = self._live_window_crop if window_mode else self._desktop_area
        extra = self._extra_crops[self._live_capture_mode]
        if primary_crop is None and not extra and (window_mode or self._desktop_speaker_box is None):
            return
        was_live = self._live_region is not None
        if was_live or self._once_region is not None:
            self._stop_live()
        extra.clear()
        if window_mode:
            self._live_window_crop = None
        else:
            self._desktop_speaker_box = None
            self._set_area(None)
        self._configure_live_session()
        self._update_area_label()
        self._persist_game_layout()
        if was_live:
            self._start_live()

    def _set_area(self, area):
        if self._desktop_area == area:
            return
        self._desktop_area = area
        self._desktop_speaker_box = None
        self._update_area_label()
        if self._live_region is not None:
            self._stop_live()
            self._start_live()
        elif self._once_region is not None:
            self._stop_live()
        elif self._live_session is not None and self._live_capture_mode == "desktop":
            self._live_session.clear_context()

    def _sync_capture_widgets(self):
        texts = LANG_TEXTS[self.current_lang]
        active = self._live_region is not None
        busy = self._once_request_id is not None
        window_mode = self._live_capture_mode == "window"
        hook_enabled = bool(self.hook_switch.get())
        hook_active = self._hook_session is not None
        self._sync_hook_controls(hook_enabled, hook_active, texts)
        self.live_capture_picker.configure(
            values=[texts[f"live_capture_{mode}"] for mode in ("desktop", "window", "once")],
            state="disabled" if active or busy else "normal",
        )
        mode = "once" if self._once_mode else self._live_capture_mode
        self.live_capture_picker.set(texts[f"live_capture_{mode}"])
        if window_mode and not hook_enabled:
            self.btn_pick_window.configure(
                text=texts["btn_pick_window"], state="disabled" if active or busy else "normal",
            )
            if not self.btn_pick_window.winfo_manager():
                self.btn_pick_window.pack(before=self.btn_area, pady=5, padx=15, fill="x")
        else:
            self.btn_pick_window.pack_forget()
        can_stop = active or busy or hook_active
        label = "btn_live_stop" if can_stop else "btn_live_start"
        self.btn_scan.configure(
            text=texts[label], fg_color="#f38ba8" if can_stop else "#a6e3a1",
            hover_color="#eba0ac" if can_stop else "#94e2d5",
        )
        if self.floating_widget:
            self.floating_widget.show_live_activity(can_stop)
            self.floating_widget.show_area_control(not hook_enabled)

    def _sync_hook_controls(self, enabled, active, texts):
        self.hook_switch.configure(text=texts["hook_on" if enabled else "hook_off"])
        label = self._hook_game_path.name if self._hook_game_path else texts["btn_pick_game"]
        if len(label) > 24:
            label = f"{label[:23]}…"
        self.btn_pick_game.configure(text=label, state="disabled" if active else "normal")
        controls = (
            (self.live_capture_picker, self.top_row, {"pady": (0, 8)}),
            (self.area_card, self.history_card, {"pady": 5}),
            (self.crop_panel, self.history_card, {"pady": 4}),
            (self.btn_area, self.btn_clear, {"pady": 5, "padx": 15}),
        )
        if enabled:
            self.btn_pick_running_game.configure(
                text=texts["hook_pick_running_game"], state="disabled" if active else "normal",
            )
            self.btn_use_hook_stream.configure(text=texts["hook_use_stream"])
            self.btn_discover_hook.configure(
                text=texts["hook_discover_ocr"], state="normal" if active else "disabled",
            )
            self.btn_clear_context.configure(state="normal" if active else "disabled")
            self._sync_hook_stream_controls()
            if not self.hook_stream_card.winfo_manager():
                self.hook_stream_card.pack(before=self.history_card, fill="x", pady=5)
            for control, _, _ in controls:
                control.pack_forget()
            if not self.btn_pick_game.winfo_manager():
                self.btn_pick_game.pack(before=self.btn_clear, pady=5, padx=15, fill="x")
        else:
            self.btn_discover_hook.configure(text=texts["hook_discover_ocr"], state="disabled")
            self.btn_clear_context.configure(state="normal")
            self.hook_stream_card.pack_forget()
            self.btn_pick_game.pack_forget()
            for control, anchor, options in controls:
                if not control.winfo_manager():
                    control.pack(before=anchor, fill="x", **options)

    def _sync_hook_stream_controls(self):
        texts = LANG_TEXTS[self.current_lang]
        session = self._hook_session
        streams = session.streams() if session is not None else ()
        selected = session.selected_stream if session is not None else None
        dual_enabled = bool(self._ocr_settings.text_hook_dual_streams)
        raw_secondary = getattr(session, "selected_secondary_stream", None) if session is not None else None
        current_secondary = (
            raw_secondary
            if (dual_enabled and isinstance(raw_secondary, str) and raw_secondary and raw_secondary != selected)
            else None
        )
        raw_speaker = getattr(session, "selected_speaker_stream", None) if session is not None else None
        current_speaker = raw_speaker if (raw_speaker is None or isinstance(raw_speaker, str)) else None
        ids: dict[str, str] = {}
        for index, stream in enumerate(streams, start=1):
            if dual_enabled and current_secondary is not None and stream.id == current_secondary:
                continue
            ids[f"{index}. {' '.join(stream.label.split())[:48]}"] = stream.id
        if dual_enabled and streams:
            ids[texts["hook_primary_off"]] = ""
        previews = {stream.id: stream.preview for stream in streams}
        valid_primary_choices = set(ids.values())
        if self._hook_stream_choice not in valid_primary_choices:
            if selected is None and dual_enabled and current_secondary is not None and "" in valid_primary_choices:
                self._hook_stream_choice = ""
            else:
                self._hook_stream_choice = selected
        choice = self._hook_stream_choice
        if ids != self._hook_stream_ids:
            self._hook_stream_ids = ids
            self.hook_stream_picker.configure(values=list(ids), state="normal" if ids else "disabled")
        label = next((label for label, stream_id in ids.items() if stream_id == choice), texts["hook_pick_stream"])
        if self.hook_stream_picker.get() != label:
            self.hook_stream_picker.set(label)
        if choice in previews:
            preview = previews[choice][:240]
        elif dual_enabled and choice == "" and current_secondary in previews:
            preview = previews[current_secondary][:240]
        elif not streams:
            preview = texts["hook_stream_waiting" if session is not None else "hook_stream_idle"]
        else:
            preview = texts["status_hook_pick_stream"]
        if self.hook_stream_preview.cget("text") != preview:
            self.hook_stream_preview.configure(text=preview)
        can_disable_primary = dual_enabled and choice == "" and selected is not None
        use_state = (
            "normal"
            if ((choice in previews and choice != selected) or can_disable_primary)
            else "disabled"
        )
        if self.btn_use_hook_stream.cget("state") != use_state:
            self.btn_use_hook_stream.configure(state=use_state)
        if dual_enabled:
            if not self._hook_secondary_row.winfo_manager():
                self._hook_secondary_row.pack(before=self._hook_aux_row, fill="x", padx=10, pady=(4, 0))
        else:
            self._hook_secondary_row.pack_forget()
        secondary_ids: dict[str, str | None] = {
            texts["hook_secondary_off"]: None,
        }
        for index, stream in enumerate(streams, start=1):
            if stream.id == selected:
                continue
            if isinstance(current_speaker, str) and current_speaker and stream.id == current_speaker:
                continue
            sec_label = f"{texts['hook_secondary_prefix']}: {index}. {' '.join(stream.label.split())[:42]}"
            secondary_ids[sec_label] = stream.id
        secondary_state = (
            "normal"
            if (session is not None and (len(secondary_ids) > 1 or current_secondary is not None))
            else "disabled"
        )
        if (
            secondary_ids != self._hook_secondary_ids
            or self.hook_secondary_stream_picker.cget("state") != secondary_state
        ):
            self._hook_secondary_ids = secondary_ids
            self.hook_secondary_stream_picker.configure(values=list(secondary_ids), state=secondary_state)
        secondary_label = next(
            (lbl for lbl, sid in secondary_ids.items() if sid == current_secondary),
            texts["hook_secondary_off"],
        )
        if self.hook_secondary_stream_picker.get() != secondary_label:
            self.hook_secondary_stream_picker.set(secondary_label)
        speaker_ids: dict[str, str | None] = {
            texts["hook_speaker_auto"]: None,
            texts["hook_speaker_off"]: "",
        }
        for index, stream in enumerate(streams, start=1):
            if stream.id == selected:
                continue
            if current_secondary is not None and stream.id == current_secondary:
                continue
            speaker_label = f"{texts['hook_speaker_prefix']}: {index}. {' '.join(stream.label.split())[:36]}"
            speaker_ids[speaker_label] = stream.id
        speaker_state = "normal" if session is not None else "disabled"
        if speaker_ids != self._hook_speaker_ids or self.hook_speaker_picker.cget("state") != speaker_state:
            self._hook_speaker_ids = speaker_ids
            self.hook_speaker_picker.configure(values=list(speaker_ids), state=speaker_state)
        speaker_label = next(
            (lbl for lbl, sid in speaker_ids.items() if sid == current_speaker),
            texts["hook_speaker_auto"],
        )
        if self.hook_speaker_picker.get() != speaker_label:
            self.hook_speaker_picker.set(speaker_label)
        discover_text = texts["hook_discover_ocr"]
        if (
            self.btn_discover_hook.cget("text") != discover_text
            or self.btn_discover_hook.cget("state") != speaker_state
        ):
            self.btn_discover_hook.configure(text=discover_text, state=speaker_state)
        return bool(streams)

    def _select_hook_secondary_stream(self, label):
        session = self._hook_session
        if session is None or label not in self._hook_secondary_ids:
            return
        choice = self._hook_secondary_ids[label]
        _UNSET = object()
        current = getattr(session, "selected_secondary_stream", _UNSET)
        if current is not _UNSET and (choice or None) == (current or None):
            return
        select_secondary = getattr(session, "select_secondary_stream", None)
        if not callable(select_secondary):
            return
        speaker_before = getattr(session, "selected_speaker_stream", _UNSET)
        try:
            select_secondary(choice)
        except (OSError, ValueError) as error:
            self._set_status("status_hook_error", "#f38ba8", str(error))
            self._sync_hook_stream_controls()
            return
        speaker_after = getattr(session, "selected_speaker_stream", _UNSET)
        if speaker_before is not _UNSET and speaker_after != speaker_before:
            self._reset_hook_subtitle()
            self._sync_hook_stream_controls()
            self._set_status("status_hook_waiting", "#f9e2af")
            return
        self._hook_pair = None
        if self._live_overlay is not None:
            self._live_overlay.clear()
        self._sync_hook_stream_controls()
        if self._status[0] != "status_live_running":
            self._set_status("status_hook_waiting", "#f9e2af")

    def _select_hook_speaker_stream(self, label):
        session = self._hook_session
        if session is None or label not in self._hook_speaker_ids:
            return
        choice = self._hook_speaker_ids[label]
        _UNSET = object()
        current = getattr(session, "selected_speaker_stream", _UNSET)
        if current is not _UNSET and choice == current:
            return
        select_speaker = getattr(session, "select_speaker_stream", None)
        if not callable(select_speaker):
            return
        try:
            select_speaker(choice)
        except (OSError, ValueError) as error:
            self._set_status("status_hook_error", "#f38ba8", str(error))
            self._sync_hook_stream_controls()
            return
        self._reset_hook_subtitle()
        self._sync_hook_stream_controls()
        self._set_status("status_hook_waiting", "#f9e2af")

    def _drain_hook_notices(self, session=None) -> bool:
        session = self._hook_session if session is None else session
        if session is None:
            return False
        poll_notice = getattr(session, "poll_hook_notice", None)
        if not callable(poll_notice):
            return False
        shown = False
        for _ in range(16):
            notice = poll_notice()
            if not (
                isinstance(notice, tuple)
                and len(notice) == 2
                and isinstance(notice[0], str)
                and isinstance(notice[1], str)
            ):
                break
            notice_code, notice_msg = notice
            clean_msg = " ".join(notice_msg.split())[:230]
            if not clean_msg:
                continue
            color = "#a6e3a1" if notice_code == "discovered" else "#f9e2af"
            self._set_status(clean_msg, color)
            shown = True
        return shown

    def _trigger_hook_ocr_discovery(self):
        session = self._hook_session
        if session is None:
            return
        discover = getattr(session, "discover_hooks_via_ocr", None)
        if not callable(discover):
            return
        try:
            started = discover()
        except (OSError, RuntimeError, ValueError) as error:
            self._set_status("status_hook_error", "#f38ba8", str(error))
            return
        if started:
            self._set_status("status_hook_discovering", "#f9e2af")
        else:
            self._drain_hook_notices(session)

    def _preview_hook_stream(self, label):
        self._hook_stream_choice = self._hook_stream_ids.get(label)
        self._sync_hook_stream_controls()

    def _use_hook_stream(self):
        session = self._hook_session
        choice = self._hook_stream_choice
        if session is None or choice is None:
            return
        disabling_primary = choice == ""
        if disabling_primary:
            if not self._ocr_settings.text_hook_dual_streams or session.selected_stream is None:
                return
            target_id = None
        else:
            if choice == session.selected_stream:
                return
            target_id = choice
        try:
            session.select_stream(target_id)
        except (OSError, ValueError) as error:
            self._set_status("status_hook_error", "#f38ba8", str(error))
            self._sync_hook_stream_controls()
            return
        if disabling_primary and getattr(session, "selected_secondary_stream", None):
            self._hook_pair = None
            if self._live_overlay is not None:
                self._live_overlay.clear()
            self._sync_hook_stream_controls()
            if self._status[0] != "status_live_running":
                self._set_status("status_hook_waiting", "#f9e2af")
            return
        self._reset_hook_subtitle()
        self._sync_hook_stream_controls()
        self._set_status("status_hook_waiting", "#f9e2af")

    def _reset_live_history_dedup(self):
        self._last_live_pairs.clear()
        self._last_canon_pairs.clear()
        self._recent_live_history.clear()
        self._hook_active_canon_pairs.clear()
        self._hook_logged_revision = None
        self._hook_logged_boxes = ()
        self._hook_logged_dual = False

    def _reset_hook_subtitle(self):
        self._hook_pair = None
        self._reset_live_history_dedup()
        if self._live_overlay is not None:
            self._live_overlay.clear()

    def _toggle_text_hook(self):
        self._stop_live()
        if self.hook_switch.get():
            self._close_live_session()
        self._sync_token_card()

    def _pick_hook_game(self):
        texts = LANG_TEXTS[self.current_lang]
        options = {"initialdir": self._hook_game_path.parent} if self._hook_game_path else {}
        filename = filedialog.askopenfilename(
            parent=self, title=texts["hook_game_dialog"], filetypes=[("Windows (.exe)", "*.exe")], **options,
        )
        if filename:
            self._save_hook_game(Path(filename))

    def _pick_running_hook_game(self):
        self._open_window_picker("hook_pick_running_game", self._select_hook_game_window)

    def _select_hook_game_window(self, target):
        from core.live.live_text_hook import _window_executable

        path = _window_executable(target.pid)
        if path is None:
            self._set_status("status_hook_not_running", "#f9e2af")
            return
        self._save_hook_game(path, target)

    def _save_hook_game(self, path, target=None):
        from core.live.live_text_hook import save_game_path

        try:
            save_game_path(_ROOT, path)
        except (OSError, ValueError) as error:
            self._set_status("status_hook_error", "#f38ba8", str(error))
            return
        self._hook_game_path = path
        self._hook_game_window = target
        self._sync_capture_widgets()
        self._set_status("status_ready", "#a6e3a1")

    def trigger_scan(self):
        if self._picker is not None or self._setup_open or self.attributes("-disabled"):
            return
        if any(
            window is not None and window.winfo_exists()
            for window in (
                self._dictionary_window,
                self._script_window,
                self._speaker_boxes_window,
                self._speaker_editor,
                self._settings_window,
                self._guide_window,
                getattr(self._settings_window, "_rules_window", None),
            )
        ):
            return
        if self._live_region is not None or self._once_request_id is not None or self._hook_session is not None:
            self._cancel_live()
        else:
            self._start_live()

    def _cancel_live(self):
        phase = getattr(self._live_session, "inference_phase", None)
        self._stop_live()
        if self._live_session is not None and phase in _MODEL_STARTUP_PHASES:
            self._close_live_session()

    def clear_screen(self):
        self._rendered_lines = ()
        if self._hook_session is not None:
            self._hook_session.clear()
            self._reset_hook_subtitle()
        elif self._live_region is not None:
            self._live_session.clear()
            self._live_overlay.clear()
            self._reset_live_history_dedup()
        elif self._once_region is not None and self._once_request_id is None:
            self._live_overlay.clear()
            self._live_overlay.hide()
            self._once_region = None
            self._completed_once_id = None
            self._reset_live_history_dedup()

    def _desktop_crop_rects(self, regions):
        source = self.desktop_region()
        return tuple(
            (
                index,
                crop,
                self._desktop_area if (index == 0 and self._desktop_area is not None)
                else self._crop_screen_region(crop, source),
            )
            for index, crop in regions
        )

    def _desktop_capture_region(self):
        if self._ocr_settings.crop_count == 1:
            return self._desktop_area or self.fullscreen_region()
        regions = self._crop_regions()
        if not regions:
            return self.fullscreen_region()
        rects = [rect for _index, _crop, rect in self._desktop_crop_rects(regions)]
        left = min(rx for rx, _ry, _rw, _rh in rects)
        top = min(ry for _rx, ry, _rw, _rh in rects)
        right = max(rx + rw for rx, _ry, rw, _rh in rects)
        bottom = max(ry + rh for _rx, ry, _rw, rh in rects)
        return left, top, max(1, right - left), max(1, bottom - top)

    @staticmethod
    def _hook_dialogue_rules(settings):
        slot_ids = settings.crop_rule_slots[:settings.crop_count]
        if settings.flow != FLOW_DIRECT or not any(slot_ids):
            return ""
        slots = {rule.id: parse_crop_rule(rule.text) for rule in load_rule_slots(_ROOT)}
        for slot_id in slot_ids:
            role, rules = slots.get(slot_id, ("dialogue", ""))
            if role == "dialogue" and rules.strip():
                return rules
        return ""

    @staticmethod
    def _build_hook_ocr_probe_factory(settings):
        from core.translation.live_models import LiveModelClient

        det_candidates = tuple(dict.fromkeys((TEXT_HOOK_DET_SIZE, settings.det, "small", "medium")))
        preferred_rec = settings.rec if settings.rec != "tiny" else "small"
        rec_candidates = tuple(dict.fromkeys((preferred_rec, "small", "medium", "tiny")))
        ready_det = next((d for d in det_candidates if d and ocr_model_ready(_ROOT, "det", d)), None)
        ready_rec = next((r for r in rec_candidates if r and ocr_model_ready(_ROOT, "rec", r)), None)
        if ready_det is None or ready_rec is None:
            return None
        return partial(
            LiveModelClient,
            ocr_settings=replace(settings, det=ready_det, rec=ready_rec, qwen_vision=False),
            request_timeout=8,
        )

    def _start_text_hook(self):
        from core.translation.live_models import LiveModelClient
        from core.live.live_text_hook import HookError, LiveTextHookSession, _window_executable, find_game_window

        if self._hook_session is not None:
            return
        if self._hook_game_path is None:
            self._set_status("status_pick_game", "#f9e2af")
            return
        try:
            target = self._hook_game_window
            if target is not None and _window_executable(target.pid) != self._hook_game_path:
                target = None
            if target is None:
                target = find_game_window(self._hook_game_path)
            region = target.bounds()
            if region is None:
                self._set_status("status_restore_window", "#f9e2af")
                return
            if not ocr_model_ready(_ROOT, "det", TEXT_HOOK_DET_SIZE):
                self._set_status("status_missing_models", "#f9e2af", f"PP-OCRv6 {TEXT_HOOK_DET_SIZE.title()} Det")
                return
            if self._live_overlay is None:
                self._live_overlay = self._live_overlay_factory(self)
            self._apply_overlay_appearance()
            self._live_overlay.prepare(region, exclude_from_capture=False)
            self._live_overlay.set_visible(target.is_foreground())
            settings = replace(self._ocr_settings, qwen_context=self._active_qwen_context, qwen_vision=False)
            models = partial(LiveModelClient, ocr_settings=settings)
            detector = partial(LiveModelClient, ocr_settings=settings, request_timeout=4)
            probe_factory = self._build_hook_ocr_probe_factory(settings)
            probe_kwargs = _supported_kwargs(
                LiveTextHookSession,
                ocr_probe_factory=probe_factory,
                dual_streams=settings.text_hook_dual_streams,
            )
            script = self._active_hook_script(settings, target)
            self._hook_session = LiveTextHookSession(
                _ROOT, target, models, detector_factory=detector, detector_size=TEXT_HOOK_DET_SIZE,
                game_path=self._hook_game_path, contextual=settings.flow == FLOW_DIRECT,
                history_turns=settings.history_turns, rules=self._hook_dialogue_rules(settings),
                game_script=script, **probe_kwargs,
            )
            self._hook_session.start()
        except HookError as error:
            self._stop_live()
            if error.code == "unsupported":
                self._set_status("status_hook_unsupported", "#f9e2af", self._hook_game_path.name)
            elif error.code == "not_running":
                self._set_status(f"status_hook_{error.code}", "#f9e2af")
            else:
                self._set_status("status_hook_error", "#f38ba8", str(error))
            return
        except (OSError, RuntimeError, Win32Error, ValueError) as error:
            self._stop_live()
            self._set_status("status_hook_error", "#f38ba8", str(error))
            return
        self._hook_target = target
        self._hook_region = region
        self._sync_capture_widgets()
        self._set_status("status_hook_waiting", "#f9e2af")

    def _poll_text_hook(self):
        try:
            region = self._hook_target.bounds()
            if callable(getattr(type(self._hook_session), "poll_snapshot", None)):
                revision, subtitle = self._hook_session.poll_snapshot()
            else:
                revision = self._hook_session.source_revision
                subtitle = self._hook_session.poll()
            has_streams = self._sync_hook_stream_controls()
            if self._status[0] in ("status_hook_waiting", "status_hook_pick_stream"):
                secondary_selected = bool(
                    self._ocr_settings.text_hook_dual_streams
                    and getattr(self._hook_session, "selected_secondary_stream", None)
                )
                needs_stream = (
                    has_streams
                    and self._hook_session.selected_stream is None
                    and not secondary_selected
                )
                waiting = "status_hook_pick_stream" if needs_stream else "status_hook_waiting"
                if waiting != self._status[0]:
                    self._set_status(waiting, "#f9e2af")
            visible = region is not None and self._hook_target.is_foreground()
            resized = region is not None and region[2:] != self._hook_region[2:]
            if region is not None and region != self._hook_region:
                if resized:
                    self._live_overlay.prepare(region, exclude_from_capture=False)
                else:
                    self._live_overlay.move(region)
                self._hook_region = region
            self._live_overlay.set_visible(visible)
        except (OSError, RuntimeError, Win32Error) as error:
            self._stop_live()
            self._set_status("status_hook_error", "#f38ba8", str(error))
            return
        if revision != self._hook_revision:
            self._hook_revision = revision
            self._hook_pair = None
            self._live_overlay.clear()
        subtitle_is_partial = subtitle is not None and getattr(subtitle, "is_partial", False) is True
        if subtitle is not None:
            if not subtitle_is_partial:
                self._hook_pair = subtitle
            self._set_status("status_live_running", "#a6e3a1")
        self._drain_hook_notices()
        line = subtitle if subtitle is not None else (self._hook_pair if resized else None)
        if line is not None:
            _, _, width, height = self._hook_region
            raw_extra = getattr(line, "extra", ())
            extra = tuple(raw_extra) if isinstance(raw_extra, (tuple, list)) else ()
            items = (line, *extra)
            anchors = tuple(
                item.box if item.box is not None and item.size == (width, height) else None
                for item in items
            )
            fallback = iter(hook_fallback_boxes(width, height, anchors))
            translated_lines = []
            for item, detected in zip(items, anchors):
                box = detected if detected is not None else next(fallback, None)
                if box is None:
                    continue
                translated_lines.append(
                    TranslatedLine(
                        box,
                        item.source,
                        item.translation,
                        compact_background=detected is None,
                        cover_source=detected is not None,
                        box_policy=HOOK_FALLBACK_POLICY if detected is None else "cover_box",
                    )
                )
            raw_tps = getattr(self._hook_session, "tokens_per_second", None)
            raw_lat = getattr(self._hook_session, "latency_ms", None)
            update = LiveUpdate(
                self._hook_region,
                tuple(translated_lines),
                token_count=self._hook_session.token_count,
                is_partial=subtitle_is_partial,
                tokens_per_second=raw_tps if isinstance(raw_tps, (int, float)) and not isinstance(raw_tps, bool) else None,
                latency_ms=raw_lat if isinstance(raw_lat, (int, float)) and not isinstance(raw_lat, bool) else None,
            )
            self._render_live_update(
                update, self._hook_region,
                record_history=subtitle is not None and getattr(subtitle, "layout_only", False) is not True,
                history_lines=items if len(translated_lines) < len(items) else None,
            )

    def _close_text_hook(self):
        if self._hook_session is not None:
            self._hook_session.close()
            self._active_script = None
            self._active_script_id = None
        self._hook_session = None
        self._hook_target = None
        self._hook_region = None
        self._hook_pair = None
        self._hook_revision = 0
        self._hook_stream_choice = None
        self._hook_secondary_ids = {}
        self._hook_speaker_ids = {}
        self._hook_active_canon_pairs.clear()
        self._hook_logged_revision = None
        self._hook_logged_boxes = ()
        self._hook_logged_dual = False

    def _start_live(self, *, reset_context=True):
        if self._once_request_id is not None:
            return
        if self._closing or self._setup_open or self._live_region is not None or self._picker is not None:
            return
        if self.hook_switch.get():
            self._start_text_hook()
            return
        once = self._once_mode
        settings = self._ocr_settings
        if (settings.flow in (FLOW_DIRECT, FLOW_NLLB_VINAI) or settings.ja_model != DEFAULT_JA_MODEL
                or (settings.det, settings.rec) != ("small", "small")):
            missing = [item.label for item in model_items(_ROOT, settings) if not item.is_ready()]
            if missing:
                self._set_status("status_missing_models", "#f9e2af", ", ".join(missing))
                return
        window_mode = self._live_capture_mode == "window"
        overlay_visible = True
        if window_mode and self._live_window is None:
            self._set_status("status_pick_window", "#f9e2af")
            return
        if self._ocr_settings.crop_count > 1 and not self._crop_regions():
            hint = "Hãy chọn ít nhất một vùng dịch." if self.current_lang == "VI" else "Select at least one region."
            self._set_status("status_live_error", "#f9e2af", hint)
            return
        try:
            self._set_status("status_live_starting", "#f9e2af")
            self.update_idletasks()
            crops = self._session_crops()
            if self._live_session is not None and crops != self._live_session_crops:
                self._close_live_session()
            self._live_session_crops = crops
            if self._live_overlay is None:
                self._live_overlay = self._live_overlay_factory(self)
            self._apply_overlay_appearance()
            self._live_overlay.set_speaker_editor(
                self._open_speaker_editor if settings.uses_game_dictionary else None,
                DICTIONARY_LABELS[self.current_lang]["edit_speaker"],
            )
            if window_mode:
                try:
                    region = self._live_window.bounds()
                except (OSError, RuntimeError, Win32Error):
                    if once:
                        self._select_live_window(None)
                    raise
                if region is None:
                    self._set_status("status_restore_window", "#f9e2af")
                    return
                self._live_overlay.prepare(region, exclude_from_capture=False)
                if not self._live_window.is_foreground():
                    try:
                        self._live_window.activate()
                    except (OSError, Win32Error):
                        # Windows may deny a foreground change. Polling will show the overlay on focus.
                        pass
                overlay_visible = self._live_window.is_foreground()
                self._live_overlay.set_visible(overlay_visible)
                if self._live_session is None:
                    self._live_session = self._create_window_live_session(self._live_window)
            else:
                region = self._desktop_capture_region()
                self._live_overlay.prepare(region)
                self._exclude_control(self)
                if self.floating_widget:
                    self._exclude_control(self.floating_widget)
                for aux in (
                    self._system_overlay,
                    self._performance_window,
                    self._dictionary_window,
                    self._script_window,
                    self._speaker_boxes_window,
                    self._speaker_editor,
                    self._settings_window,
                    self._guide_window,
                    getattr(self._settings_window, "_rules_window", None),
                ):
                    if aux is not None and hasattr(aux, "state"):
                        self._exclude_control(aux)
                if self._live_session is None:
                    self._live_session = self._live_session_factory()
            if once:
                request_id = self._live_session.request_once(region)
                if request_id is None:
                    raise RuntimeError("The translation session is busy. Try again.")
            elif reset_context:
                self._live_session.start(region)
            else:
                self._live_session.start(region, reset_context=False)
        except Exception as error:
            self._abort_live(error)
            return

        if once:
            self._once_region = region
            self._once_request_id = request_id
            self._completed_once_id = None
            self._sync_capture_widgets()
            self._set_status("status_once_busy", "#f9e2af")
            return
        self._live_region = region
        self._sync_capture_widgets()
        if not overlay_visible:
            self._set_status("status_live_focus_window", "#f9e2af")

    def _stop_live(self, *, reset_context=True, close_pending_models=True):
        self._close_text_hook()
        startup_pending = getattr(self._live_session, "model_startup_pending", False) is True
        if self._live_session is not None and (self._live_region is not None or self._once_region is not None):
            if reset_context:
                self._live_session.stop()
            else:
                self._live_session.stop(reset_context=False)
        self._live_region = None
        self._once_region = None
        self._once_request_id = None
        self._completed_once_id = None
        self._rendered_lines = ()
        if close_pending_models and startup_pending:
            self._close_live_session()
        self._live_window_paused = False
        self._reset_live_history_dedup()
        self._hide_token_tooltip()
        self._update_token_meter(0)
        if self._live_overlay is not None:
            self._live_overlay.hide()
        self._restore_capture_controls()
        self._sync_capture_widgets()
        self._set_status("status_ready", "#a6e3a1")

    def _restore_capture_controls(self):
        for control in self._excluded_controls:
            if not control.winfo_exists():
                continue
            try:
                set_capture_exclusion(control, False)
            except (OSError, RuntimeError, Win32Error):
                pass
        self._excluded_controls.clear()

    @staticmethod
    def _control_pending_show(control):
        return (
            isinstance(control, ctk.CTkToplevel)
            and bool(getattr(control, "_windows_set_titlebar_color_called", False))
            and not getattr(control, "_withdraw_called_after_windows_set_titlebar_color", False)
            and not getattr(control, "_iconify_called_after_windows_set_titlebar_color", False)
            and getattr(control, "_state_before_windows_set_titlebar_color", "normal") == "normal"
        )

    def _exclude_auxiliary_window(self, window) -> bool:
        if window is None:
            return False
        if (self._live_region is not None or self._once_request_id is not None) and (
            self._live_capture_mode == "desktop"
        ):
            try:
                self._exclude_control(window)
            except RuntimeError as error:
                if hasattr(window, "winfo_exists") and window.winfo_exists():
                    window.destroy()
                self._abort_live(error)
                return False
        return True

    def _exclude_control(self, control):
        if control in self._excluded_controls or not control.winfo_exists():
            return
        state = control.state()
        if state != "normal" and not (state == "withdrawn" and self._control_pending_show(control)):
            return
        control.update_idletasks()
        try:
            set_capture_exclusion(control)
        except (OSError, RuntimeError, Win32Error) as error:
            raise RuntimeError(f"Could not exclude {APP_NAME} controls from capture. {error}") from error
        self._excluded_controls.append(control)

    def _abort_live(self, error):
        self._stop_live()
        if self._live_capture_mode == "window":
            self._close_live_session()
        self._set_status("status_live_error", "#f38ba8", str(error))

    def _show_inference_status(self, fallback):
        status = _INFERENCE_STATUS.get(getattr(self._live_session, "inference_phase", None), fallback)
        if self._status[0] != status:
            self._set_status(status, "#f9e2af")

    def _poll_live(self):
        if self._hook_session is not None:
            self._poll_text_hook()
            return
        if self._once_region is not None:
            self._poll_live_once()
            return
        if self._live_region is None:
            return
        overlay_visible = True
        if self._live_capture_mode == "window":
            try:
                overlay_visible = self._track_live_window()
            except (OSError, RuntimeError, Win32Error) as error:
                self._abort_live(error)
                return
            if overlay_visible is None:
                return
            if not overlay_visible and self._status[0] != "status_live_focus_window":
                self._set_status("status_live_focus_window", "#f9e2af")
            elif overlay_visible and self._status[0] == "status_live_focus_window":
                if self._last_live_pairs:
                    self._set_status("status_live_running", "#a6e3a1")
                else:
                    self._set_status("status_live_waiting", "#f9e2af")
        update = self._live_session.poll()
        if update is None or getattr(update, "request_id", None) is not None or update.region != self._live_region:
            if overlay_visible and self._status[0] != "status_live_running":
                self._show_inference_status("status_live_waiting")
            return
        if update.error:
            self._abort_live(update.error)
            return

        self._render_live_update(update, update.region)
        is_partial = getattr(update, "is_partial", False) is True
        render_id = getattr(update, "render_id", None)
        if not is_partial and render_id is not None:
            self._live_session.acknowledge_render(render_id)
        if overlay_visible:
            if update.lines:
                self._set_status("status_live_running", "#a6e3a1")
            else:
                self._show_inference_status("status_live_waiting")

    def _poll_live_once(self):
        region = self._once_region
        if self._live_capture_mode == "window":
            try:
                bounds = self._live_window.bounds()
            except (OSError, RuntimeError, Win32Error) as error:
                self._select_live_window(None)
                self._set_status("status_live_error", "#f38ba8", str(error))
                return
            if bounds is None:
                if self._once_request_id is not None:
                    self._stop_live()
                    self._set_status("status_restore_window", "#f9e2af")
                else:
                    self._live_overlay.set_visible(False)
                return
            if bounds[2:] != region[2:]:
                self._stop_live()
                self._set_status("status_once_resized", "#f9e2af")
                return
            try:
                if bounds != region:
                    self._live_overlay.move(bounds)
                    self._once_region = region = bounds
                self._live_overlay.set_visible(self._live_window.is_foreground())
            except (OSError, RuntimeError, Win32Error) as error:
                self._abort_live(error)
                return
        replay = self._once_request_id is None
        request_id = self._completed_once_id if replay else self._once_request_id
        if request_id is None:
            return
        update = self._live_session.poll()
        if update is None or getattr(update, "request_id", None) != request_id:
            if not replay:
                self._show_inference_status("status_once_busy")
            return
        if getattr(update, "is_partial", False) is True:
            self._render_live_update(update, region)
            return
        self._once_request_id = None
        self._completed_once_id = None
        if replay and update.error:
            self._set_status("status_live_error", "#f38ba8", str(update.error))
            return
        self._restore_capture_controls()
        self._sync_capture_widgets()
        if update.error:
            self._once_region = None
            self._reset_live_history_dedup()
            self._live_overlay.hide()
            if getattr(self._live_session, "model_startup_pending", False) is True:
                self._close_live_session()
            self._set_status("status_live_error", "#f38ba8", str(update.error))
            return
        if update.lines and self._live_capture_mode == "desktop":
            # The desktop frame is already captured, so the retained subtitles can appear in screenshots.
            try:
                self._live_overlay.set_capture_exclusion(False)
            except (OSError, RuntimeError, Win32Error) as error:
                self._abort_live(error)
                return
        self._render_live_update(update, region)
        if update.lines:
            self._set_status("status_ready", "#a6e3a1")
        else:
            self._once_region = None
            self._live_overlay.hide()
            self._set_status("status_once_empty", "#f9e2af")

    def _render_live_update(self, update, region, *, record_history=True, history_lines=None):
        token_count = getattr(update, "token_count", None)
        if token_count is not None and token_count != self._token_count:
            self._update_token_meter(token_count)
        tps = getattr(update, "tokens_per_second", None)
        lat = getattr(update, "latency_ms", None)
        has_tps = isinstance(tps, (int, float)) and not isinstance(tps, bool)
        has_lat = isinstance(lat, (int, float)) and not isinstance(lat, bool)
        if has_tps or has_lat:
            self._update_speed_meter(
                tps if has_tps else None,
                lat if has_lat else None,
            )
            if getattr(update, "is_partial", False) is not True:
                self._record_performance_event(self._tokens_per_second, self._last_latency_ms)
        self._rendered_lines = update.lines
        self._live_overlay.render(region, update.lines)
        if getattr(update, "is_partial", False) is True or not record_history:
            return
        is_hook = self._hook_session is not None
        current_boxes = tuple(getattr(line, "box", None) for line in update.lines) if is_hook else ()
        same_rev_hook_dedup = (
            is_hook
            and self._hook_revision == self._hook_logged_revision
            and (
                self._hook_logged_dual
                or current_boxes != self._hook_logged_boxes
                or any(getattr(line, "cover_source", False) for line in update.lines)
            )
        )
        both_hook_slots_active = bool(
            is_hook
            and self._ocr_settings.text_hook_dual_streams
            and getattr(self._hook_session, "selected_stream", None)
            and getattr(self._hook_session, "selected_secondary_stream", None)
        )
        history_lines = update.lines if history_lines is None else history_lines
        dedup_active_hook = is_hook and (
            same_rev_hook_dedup
            or len(history_lines) > 1
            or len(self._hook_active_canon_pairs) > 1
            or both_hook_slots_active
            or self._hook_logged_dual
        )
        current_canon_pairs: set[tuple[str, str]] = set()
        pairs = set()
        seen_in_update = set()
        for line in history_lines:
            pair = (line.source, line.translation)
            pairs.add(pair)
            canonical_key = canonical_live_key(line.source)
            canon_source = canonical_key or line.source.strip()
            dedup_key = (canon_source, line.translation.strip())
            current_canon_pairs.add(dedup_key)
            if dedup_key in seen_in_update:
                continue
            seen_in_update.add(dedup_key)
            use_recent_window = (
                not is_hook
                and getattr(line, "role", "dialogue") != "speaker"
                and len(canonical_key) >= 6
            )
            if dedup_active_hook and dedup_key in self._hook_active_canon_pairs:
                continue
            if not is_hook and dedup_key in self._last_canon_pairs:
                if use_recent_window and dedup_key in self._recent_live_history:
                    self._recent_live_history.remove(dedup_key)
                    self._recent_live_history.append(dedup_key)
            elif use_recent_window and dedup_key in self._recent_live_history:
                self._recent_live_history.remove(dedup_key)
                self._recent_live_history.append(dedup_key)
            else:
                self.add_history_log(line.source, line.translation)
                if use_recent_window and line.source.strip():
                    self._recent_live_history.append(dedup_key)
        self._last_live_pairs = pairs
        self._last_canon_pairs = current_canon_pairs
        if is_hook:
            self._hook_active_canon_pairs = current_canon_pairs
            self._hook_logged_revision = self._hook_revision
            self._hook_logged_boxes = current_boxes
            self._hook_logged_dual = both_hook_slots_active

    def _track_live_window(self):
        region = self._live_window.bounds()
        if region is None:
            if not self._live_window_paused:
                if self._active_dictionary is not None:
                    self._live_session.stop(reset_context=False)
                else:
                    self._live_session.stop()
                self._live_overlay.hide()
                self._live_window_paused = True
                self._set_status("status_window_paused", "#f9e2af")
            return None
        if self._live_window_paused or region != self._live_region:
            if self._live_window_paused or region[2:] != self._live_region[2:]:
                self._live_overlay.prepare(region, exclude_from_capture=False)
                if self._live_window_paused and self._active_dictionary is not None:
                    self._live_session.start(region, reset_context=False)
                else:
                    self._live_session.start(region)
                self._set_status("status_live_waiting", "#f9e2af")
            else:
                self._live_overlay.move(region)
                self._live_session.move(region)
            self._live_region = region
            self._live_window_paused = False
        overlay_visible = self._live_window.is_foreground()
        self._live_overlay.set_visible(overlay_visible)
        return overlay_visible

    def _close_live_session(self):
        self._retired_live_sessions = [
            session for session in self._retired_live_sessions if not session.model_shutdown_complete
        ]
        if self._once_region is not None:
            self._stop_live(close_pending_models=False)
        if self._live_session is not None:
            self._live_session.close()
            if not self._live_session.model_shutdown_complete:
                self._retired_live_sessions.append(self._live_session)
            self._live_session = None
        self._live_session_crops = None
        self._reset_live_history_dedup()
        self._active_dictionary = None
        self._active_dictionary_id = None
        if self._hook_session is None:
            self._active_script = None
            self._active_script_id = None

    def quit_all(self):
        if self._closing:
            return
        self._closing = True
        self.after_cancel(self._poll_id)
        if self._system_poll_id is not None:
            self.after_cancel(self._system_poll_id)
            self._system_poll_id = None
        if self._system_overlay is not None and self._system_overlay.winfo_exists():
            self._system_overlay.destroy()
            self._system_overlay = None
        self._system_monitor.close()
        if self._translation_hotkey is not None:
            keyboard.remove_hotkey(self._translation_hotkey)
        if self._picker is not None:
            if isinstance(self._picker, RegionPicker):
                self._picker.close()
            else:
                self._picker.destroy()
        self._close_text_hook()
        self._close_live_session()
        if self._live_overlay is not None:
            self._live_overlay.close()
        lease = getattr(self, "_timer_lease", None)
        if lease is not None:
            lease.release()
        for window in (self._settings_window, self._dictionary_window, self._script_window,
                       self._speaker_boxes_window, self._speaker_editor, self._performance_window):
            if window is not None and window.winfo_exists():
                window.destroy()
        self.destroy()
