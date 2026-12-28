"""Select a live translation preset or edit its component settings."""

from dataclasses import dataclass, replace
import inspect
from math import cos, tau
import sys
from time import monotonic
from tkinter import Canvas, StringVar
from tkinter.colorchooser import askcolor

import customtkinter as ctk
from PIL import Image
import win32api
import win32con
import win32gui

from core.app_update import display_version
from core.config import ASSETS_DIR
from core.settings.ocr_settings import (
    DEFAULT_JA_MODEL,
    DEFAULT_QWEN_QUANT,
    DEFAULT_TRANSLATION_COLOR,
    FLOW_DIRECT,
    FLOW_NLLB_VINAI,
    FLOW_PIVOT,
    HISTORY_TURNS_MAX,
    OVERLAY_BG_OPACITY_MAX,
    OVERLAY_BG_OPACITY_MIN,
    OVERLAY_FONT_SCALE_MAX,
    OVERLAY_FONT_SCALE_MIN,
    OVERLAY_IDLE_TIMEOUT_MAX,
    valid_overlay_idle_timeout,
    valid_post_translation_delay,
    INTERFACE_ADVANCED,
    INTERFACE_MINIMAL,
    OCR_SIZES,
    PRESETS,
    QWEN_4B_LIVE_V1,
    QWEN_BACKEND_AUTO,
    QWEN_BACKEND_CUDA,
    QWEN_BACKEND_VULKAN,
    QWEN_CONTEXT_MAX,
    QWEN_CONTEXT_MIN,
    QWEN_MODEL_LABELS,
    QWEN_SPEC_DFLASH,
    QWEN_SPEC_EAGLE3_V1,
    QWEN_SPEC_EAGLE3_V2,
    QWEN_SPEC_EAGLE3_V3,
    QWEN_SPEC_EAGLE3_V4,
    QWEN_SPEC_EAGLE3_V5,
    QWEN_SPEC_NONE,
    QWEN_TEMPERATURE_MAX,
    QWEN_TEMPERATURE_MIN,
    STANDARD_QWEN_SPECULATIVE_MODES,
    normalize_qwen_temperature,
    qwen_speculative_options,
    supports_qwen_thinking,
    supports_qwen_vision,
    valid_history_turns,
)
from core.setup.setup_models import (
    model_items, qwen_dflash_path, qwen_eagle3_v1_path, qwen_eagle3_v2_path, qwen_eagle3_v3_path,
    qwen_eagle3_v4_label, qwen_eagle3_v4_path, qwen_eagle3_v5_label, qwen_eagle3_v5_path,
    qwen_quant_options,
)
from frontend.settings.preset_slider import PresetSlider
from frontend.settings.qwen_rules_window import QwenRulesWindow


_OCR_OPTIONS = {f"PP-OCRv6 {size.title()}": size for size in OCR_SIZES}
_JA_OPTIONS = {"Mitsua ElanMT": DEFAULT_JA_MODEL, "NLLB-200 Distilled 600M": "nllb"}
PREVIEW_QWEN_LIVE_V1 = QWEN_4B_LIVE_V1
SINGULARITY_PRESET_NAME = "Singularity"
PREVIEW_QWEN_LIVE_V1_LABEL = "Singularity · Live Medium"
PREVIEW_QWEN_LIVE_V1_QUANTS = qwen_quant_options(QWEN_4B_LIVE_V1)
SINGULARITY_SPEC_NONE = QWEN_SPEC_NONE
SINGULARITY_SPEC_EAGLE3_V4 = QWEN_SPEC_EAGLE3_V4
SINGULARITY_SPEC_EAGLE3_V5 = QWEN_SPEC_EAGLE3_V5
SINGULARITY_SPEC_DEFAULT = SINGULARITY_SPEC_EAGLE3_V5
SINGULARITY_SPEC_OPTIONS = (
    SINGULARITY_SPEC_NONE,
    SINGULARITY_SPEC_EAGLE3_V4,
    SINGULARITY_SPEC_EAGLE3_V5,
)


@dataclass(frozen=True)
class _SingularityModel:
    id: str
    label: str
    quants: tuple[str, ...] = PREVIEW_QWEN_LIVE_V1_QUANTS
    default_quant: str = DEFAULT_QWEN_QUANT
    speculatives: tuple[str, ...] = SINGULARITY_SPEC_OPTIONS
    default_speculative: str = SINGULARITY_SPEC_DEFAULT
    supports_vision: bool = False
    supports_thinking: bool = False
    speculatives_by_quant: dict[str, tuple[str, ...]] | None = None

    def speculatives_for(self, quant: str) -> tuple[str, ...]:
        if self.speculatives_by_quant is not None and quant in self.speculatives_by_quant:
            return self.speculatives_by_quant[quant]
        return self.speculatives


SINGULARITY_MODELS: tuple[_SingularityModel, ...] = (
    _SingularityModel(
        id=PREVIEW_QWEN_LIVE_V1,
        label=PREVIEW_QWEN_LIVE_V1_LABEL,
        quants=PREVIEW_QWEN_LIVE_V1_QUANTS,
        default_quant=DEFAULT_QWEN_QUANT,
        speculatives=SINGULARITY_SPEC_OPTIONS,
        default_speculative=SINGULARITY_SPEC_DEFAULT,
        supports_vision=False,
        supports_thinking=False,
        speculatives_by_quant={
            quant: qwen_speculative_options(QWEN_4B_LIVE_V1, quant)
            for quant in PREVIEW_QWEN_LIVE_V1_QUANTS
        },
    ),
)
_SINGULARITY_MODELS_BY_ID = {spec.id: spec for spec in SINGULARITY_MODELS}
_DEFAULT_SINGULARITY_MODEL = SINGULARITY_MODELS[0]


def is_singularity_model(variant: str) -> bool:
    return variant in _SINGULARITY_MODELS_BY_ID


def singularity_model_spec(variant: str) -> _SingularityModel | None:
    return _SINGULARITY_MODELS_BY_ID.get(variant)


def _singularity_speculatives_for(variant: str, quant: str) -> tuple[str, ...]:
    spec = singularity_model_spec(variant)
    return spec.speculatives_for(quant) if spec is not None else ()


def _clamp_singularity_speculative(choices: tuple[str, ...], preferred: str) -> str:
    if preferred in choices:
        return preferred
    if SINGULARITY_SPEC_EAGLE3_V4 in choices:
        return SINGULARITY_SPEC_EAGLE3_V4
    return choices[-1] if len(choices) > 1 else SINGULARITY_SPEC_NONE


def _model_supports_vision(variant: str) -> bool:
    spec = singularity_model_spec(variant)
    return spec.supports_vision if spec is not None else supports_qwen_vision(variant)


def _model_supports_thinking(variant: str) -> bool:
    spec = singularity_model_spec(variant)
    return spec.supports_thinking if spec is not None else supports_qwen_thinking(variant)


def singularity_models_payload() -> list[dict]:
    return [
        {
            "id": spec.id,
            "label": spec.label,
            "quants": list(spec.quants),
            "default_quant": spec.default_quant,
            "speculatives": list(spec.speculatives),
            "speculatives_by_quant": {q: list(spec.speculatives_for(q)) for q in spec.quants},
            "default_speculative": spec.default_speculative,
            "supports_vision": spec.supports_vision,
            "supports_thinking": spec.supports_thinking,
        }
        for spec in SINGULARITY_MODELS
    ]


_SINGULARITY_PRESET_FIELDS = {
    "det": "small",
    "rec": "small",
    "ja_model": DEFAULT_JA_MODEL,
    "flow": FLOW_DIRECT,
    "qwen_model": _DEFAULT_SINGULARITY_MODEL.id,
    "qwen_quant": _DEFAULT_SINGULARITY_MODEL.default_quant,
    "qwen_speculative": _DEFAULT_SINGULARITY_MODEL.default_speculative,
}
_QWEN_MODEL_NAMES = {
    **{variant: label.removesuffix(f" {DEFAULT_QWEN_QUANT}") for variant, label in QWEN_MODEL_LABELS.items()},
    **{spec.id: spec.label for spec in SINGULARITY_MODELS},
}
_PRESET_NAMES = tuple(PRESETS)
_UI_PRESET_NAMES = _PRESET_NAMES
_LOCKED_FLOW_PRESETS = ("Flash", "Medium")


def _qwen_quants_for(variant: str) -> tuple[str, ...]:
    spec = singularity_model_spec(variant)
    if spec is not None:
        return spec.quants
    return qwen_quant_options(variant)


@dataclass(frozen=True)
class _PresetAppearance:
    ink: str
    highlight: str
    surface: str
    border: str
    control: str
    hover: str
    selected: str
    static_text_mix: float = 0.0


_STANDARD = _PresetAppearance(
    "#e9ecfa", "#e9ecfa", "#242438", "#3a3a52", "#216699", "#144870", "#334a73", 0.0,
)
_PRESET_APPEARANCES = {
    "Ultra": _PresetAppearance("#d3c7ff", "#eee3ff", "#272542", "#7774cc", "#373c73", "#474e8e", "#464b92", 0.60),
    "Extreme": _PresetAppearance("#b5f4c0", "#e4ffce", "#20382e", "#509668", "#24523e", "#347050", "#336c4d", 0.80),
    "Ultimate": _PresetAppearance("#ffcf9f", "#fff0c5", "#3d282a", "#bb713d", "#653822", "#854a2b", "#8b481f", 0.95),
    SINGULARITY_PRESET_NAME: _PresetAppearance(
        "#f5dfab", "#fff2c7", "#0c0718", "#d6b26e", "#22163a", "#322052", "#3a255e", 0.95,
    ),
}


def _mix_colors(start, end, amount):
    channels = [(int(start[i:i + 2], 16), int(end[i:i + 2], 16)) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(low + (high - low) * amount):02x}" for low, high in channels)


def _static_text_color(theme: _PresetAppearance) -> str:
    if theme.static_text_mix <= 0:
        return _STANDARD.ink
    return _mix_colors(_STANDARD.ink, theme.ink, theme.static_text_mix)


def _static_muted_color(theme: _PresetAppearance) -> str:
    if theme.static_text_mix <= 0:
        return "#bac2de"
    return _mix_colors("#bac2de", theme.ink, theme.static_text_mix * 0.75)


def _call_with_appearance(callback, *args, appearance=None):
    if appearance is None:
        return callback(*args)
    try:
        params = inspect.signature(callback).parameters
    except (TypeError, ValueError):
        return callback(*args)
    if "appearance" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return callback(*args, appearance=appearance)
    return callback(*args)


_LABELS = {
    "VI": {
        "title": "Cài đặt Live Trans", "custom": "Tùy chỉnh", "advanced": "Nâng cao",
        "interface": "Giao diện", "minimal_interface": "Tối giản", "advanced_interface": "Nâng cao",
        "translation_color": "Màu chữ bản dịch", "choose_color": "Chọn màu", "default_color": "Mặc định",
        "overlay_font_scale": "Cỡ chữ phụ đề",
        "overlay_bg_opacity": "Độ mờ nền phụ đề",
        "overlay_text_outline": "Viền chữ phụ đề",
        "overlay_idle_timeout": "Tự mờ phụ đề khi hết thoại (ms)",
        "overlay_idle_timeout_hint": "0 = luôn hiển thị. Sau thời gian này không có thoại mới, phụ đề mờ dần rồi biến mất.",
        "invalid_overlay_idle_timeout": f"Nhập thời gian tự mờ nguyên từ 0 đến {OVERLAY_IDLE_TIMEOUT_MAX} ms.",
        "crop_count": "Số vùng dịch", "history_turns": "Lượt thoại trong ngữ cảnh (0 = Tắt)",
        "post_translation_delay": "Thời gian chờ sau khi hiện bản dịch (ms)",
        "delay_hint": "0–5.000 ms; 0 = không chờ.",
        "invalid_delay": "Nhập thời gian chờ nguyên từ 0 đến 5.000 ms.",
        "invalid_history": f"Nhập số lượt thoại nguyên từ 0 đến {HISTORY_TURNS_MAX}.",
        "det": "Dò vùng chữ (det)", "rec": "Đọc nội dung (rec)", "flow": "Luồng dịch",
        "ja_model": "Mô hình Nhật → Anh", "context": "Context {model}",
        "qwen_quant": "Lượng tử",
        "qwen_temperature": "Độ sáng tạo (Temperature)",
        "qwen_temperature_hint": "0.0 = ổn định, bám sát bản gốc (mặc định). Xem thêm ở Hướng dẫn.",
        "qwen_thinking": "Thinking",
        "qwen_vision": "Vision",
        "qwen_vision_hint": "Vision cần mô hình Qwen có bộ chiếu ảnh.",
        "qwen_backend": "Bộ chạy GPU",
        "qwen_backend_auto": "Tự động (Ưu tiên Vulkan)",
        "qwen_backend_cuda": "CUDA 12 (NVIDIA)",
        "qwen_backend_vulkan": "Vulkan",
        "qwen_speculative": "Tăng tốc giải mã",
        "qwen_spec_none": "Không",
        "qwen_spec_dflash": "DFlash",
        "qwen_spec_eagle3_v1": "Live EAGLE 3 v1",
        "qwen_spec_eagle3_v2": "Live EAGLE 3 v2",
        "qwen_spec_eagle3_v3": "Live EAGLE 3 v3",
        "qwen_spec_eagle3_v4": "Live EAGLE 3 v4",
        "qwen_spec_eagle3_v5": "Live EAGLE 3 v5",
        "qwen_spec_missing": "Chưa tải gói này — tải tùy chọn tại Quản lý mô hình → Bộ chạy → Tăng tốc Qwen.",
        "qwen_spec_4b_only": "Chỉ áp dụng cho Qwen 4B (khi tắt Thinking và Vision).",
        "qwen_vision_fast": "Vision dịch nhanh (bỏ chép chữ gốc)",
        "pivot": "Nhật → Anh → Việt", "direct": "Nhật → Việt · Anh → Việt",
        "nllb-vinai": "Nhật → Việt · Anh → Việt (NLLB + VinAI)",
        "english_direct": "Anh → Việt",
        "guide": "Áp dụng ở lần Bắt đầu tiếp theo.",
        "save": "Lưu", "missing": "Đóng Cài đặt và mở Quản lý mô hình để tải:\n{models}",
        "invalid_context": "Nhập context Qwen từ 1.000 đến 25.000 token.",
        "error": "Chưa lưu được cài đặt.",
        "active_rule": "Quy tắc chung · {name}", "no_rule": "Không có", "manage_rules": "Quản lý quy tắc",
        "shared_rule_hint": "Áp dụng cho tất cả vùng khi dùng Qwen. Bấm Lưu để áp dụng.",
        "text_hook_dual_streams": "Đa luồng Text Hook (2 luồng chữ song song)",
        "singularity_model": "Phiên bản",
        "singularity_preview": "Singularity ({model}) đang hoàn thiện bộ tăng tốc Live EAGLE 3 — sắp mở.",
    },
    "EN": {
        "title": "Live Trans settings", "custom": "Custom", "advanced": "Advanced",
        "interface": "Interface", "minimal_interface": "Minimal", "advanced_interface": "Advanced",
        "translation_color": "Translation text color", "choose_color": "Choose color", "default_color": "Default",
        "overlay_font_scale": "Subtitle font size",
        "overlay_bg_opacity": "Background opacity",
        "overlay_text_outline": "Text outline",
        "overlay_idle_timeout": "Fade subtitles after idle (ms)",
        "overlay_idle_timeout_hint": "0 = always show. When no new dialogue arrives for this long, subtitles gradually fade out.",
        "invalid_overlay_idle_timeout": f"Enter a whole number from 0 to {OVERLAY_IDLE_TIMEOUT_MAX} ms for subtitle fading.",
        "crop_count": "Translation regions", "history_turns": "Dialogue turns in context (0 = Off)",
        "post_translation_delay": "Wait after showing translation (ms)",
        "delay_hint": "0–5,000 ms; 0 = no wait.",
        "invalid_delay": "Enter a whole number from 0 to 5,000 ms for the delay.",
        "invalid_history": f"Enter a whole number from 0 to {HISTORY_TURNS_MAX} for dialogue turns.",
        "det": "Find text regions (det)", "rec": "Read text (rec)", "flow": "Translation flow",
        "ja_model": "Japanese → English model", "context": "Context {model}",
        "qwen_quant": "Quantization",
        "qwen_temperature": "Temperature",
        "qwen_temperature_hint": "0.0 = consistent, faithful (default). See Guide for details.",
        "qwen_thinking": "Thinking",
        "qwen_vision": "Vision",
        "qwen_vision_hint": "Vision requires a Qwen model with an image projector.",
        "qwen_backend": "GPU backend",
        "qwen_backend_auto": "Auto (Prefer Vulkan)",
        "qwen_backend_cuda": "CUDA 12 (NVIDIA)",
        "qwen_backend_vulkan": "Vulkan",
        "qwen_speculative": "Speculative decoding",
        "qwen_spec_none": "Off",
        "qwen_spec_dflash": "DFlash",
        "qwen_spec_eagle3_v1": "Live EAGLE 3 v1",
        "qwen_spec_eagle3_v2": "Live EAGLE 3 v2",
        "qwen_spec_eagle3_v3": "Live EAGLE 3 v3",
        "qwen_spec_eagle3_v4": "Live EAGLE 3 v4",
        "qwen_spec_eagle3_v5": "Live EAGLE 3 v5",
        "qwen_spec_missing": "Not installed — optional download in Model Manager → Runtimes → Tăng tốc Qwen.",
        "qwen_spec_4b_only": "Applies to Qwen 4B only (with Thinking and Vision off).",
        "qwen_vision_fast": "Fast Vision (skip source echo)",
        "pivot": "Japanese → English → Vietnamese", "direct": "Japanese → Vietnamese · English → Vietnamese",
        "nllb-vinai": "Japanese → Vietnamese · English → Vietnamese (NLLB + VinAI)",
        "english_direct": "English → Vietnamese",
        "guide": "Applies the next time you press Start.",
        "save": "Save", "missing": "Close Settings and open Model Manager to install:\n{models}",
        "invalid_context": "Enter a Qwen context from 1,000 to 25,000 tokens.",
        "error": "Settings could not be saved.",
        "active_rule": "Shared rule · {name}", "no_rule": "None", "manage_rules": "Manage rules",
        "shared_rule_hint": "Applies to all regions when using Qwen. Select Save to apply.",
        "text_hook_dual_streams": "Dual Text Hook streams (2 parallel streams)",
        "singularity_model": "Model version",
        "singularity_preview": "Singularity ({model}) is finalizing Live EAGLE 3 acceleration — coming soon.",
    },
}


def _label_for(options, value):
    return next(label for label, option in options.items() if option == value)


def _routing_preset_index(flow, ja_model, qwen_model):
    if flow == FLOW_DIRECT and is_singularity_model(qwen_model):
        return _PRESET_NAMES.index(SINGULARITY_PRESET_NAME)
    for index, preset in enumerate(PRESETS.values()):
        if preset.flow != flow:
            continue
        if flow == FLOW_NLLB_VINAI or (preset.qwen_model if flow == FLOW_DIRECT else preset.ja_model) == (
            qwen_model if flow == FLOW_DIRECT else ja_model
        ):
            return index
    return 0


def _initial_preset_index(settings):
    if settings.preset:
        return _PRESET_NAMES.index(settings.preset)
    return _routing_preset_index(settings.flow, settings.ja_model, settings.qwen_model)


_SPECULATIVE_REQUIREMENTS = {
    QWEN_SPEC_DFLASH: ("DFlash (Qwen 4B)", qwen_dflash_path),
    QWEN_SPEC_EAGLE3_V1: ("Live EAGLE 3 v1 (Qwen 4B)", qwen_eagle3_v1_path),
    QWEN_SPEC_EAGLE3_V2: ("Live EAGLE 3 v2 (Qwen 4B)", qwen_eagle3_v2_path),
    QWEN_SPEC_EAGLE3_V3: ("Live EAGLE 3 v3 (Qwen 4B)", qwen_eagle3_v3_path),
}
_SINGULARITY_SPEC_REQUIREMENTS = {
    QWEN_SPEC_EAGLE3_V4: (qwen_eagle3_v4_label, qwen_eagle3_v4_path),
    QWEN_SPEC_EAGLE3_V5: (qwen_eagle3_v5_label, qwen_eagle3_v5_path),
}


def selection_status(root, settings, texts, *, original):
    """Return the same validation message and severity for either settings window."""
    if settings is None:
        return texts["invalid_context"], "#f9e2af"
    check_pipeline = settings == original or not settings.same_pipeline_as(original)
    if check_pipeline:
        try:
            missing = [item.label for item in model_items(root, settings) if not item.is_ready()]
        except Exception as error:
            return f"{texts['error']}\n{error}", "#f38ba8"
        if (
            settings.flow == FLOW_DIRECT
            and not settings.qwen_vision
            and not settings.qwen_thinking
        ):
            if settings.qwen_model == "4b" and settings.qwen_speculative in _SPECULATIVE_REQUIREMENTS:
                spec_label, path_fn = _SPECULATIVE_REQUIREMENTS[settings.qwen_speculative]
                target_path = path_fn(root, settings.qwen_model)
                if target_path is None or not target_path.is_file():
                    missing.append(spec_label)
            elif is_singularity_model(settings.qwen_model) and settings.qwen_speculative in _SINGULARITY_SPEC_REQUIREMENTS:
                label_fn, path_fn = _SINGULARITY_SPEC_REQUIREMENTS[settings.qwen_speculative]
                target_path = path_fn(root, settings.qwen_model, settings.qwen_quant)
                if target_path is None or not target_path.is_file():
                    missing.append(label_fn(settings.qwen_model, settings.qwen_quant))
        if missing:
            models = "\n".join(f"• {label}" for label in missing)
            return texts["missing"].format(models=models), "#f9e2af"
    return "", "#f9e2af"


class OCRSettingsWindow(ctk.CTkToplevel):
    _on_rules_changed = None
    _on_auxiliary_window = None

    def __init__(self, parent, root, settings, language, on_save, *,
                 on_update=None, on_dictionary=None, on_speaker_boxes=None, on_script=None,
                 on_rules_changed=None, on_auxiliary_window=None):
        super().__init__(parent)
        self._parent = parent
        self._root_path = root
        self._original = settings
        self._on_save = on_save
        self._on_rules_changed = on_rules_changed
        self._on_auxiliary_window = on_auxiliary_window
        self._texts = _LABELS[language]
        self._language = language
        self._selected_rule = settings.qwen_rule
        self._qwen_model = settings.qwen_model
        self._locked_flow = settings.preset in _LOCKED_FLOW_PRESETS
        self._rules_window = None
        self._appearance = None
        self._appearance_animated = None
        self._appearance_job = None
        self._appearance_started = 0.0
        self._ultimate_sky = None
        self._field_labels = {}
        self._primary_labels = []
        self._muted_labels = []
        self._update_settings = None
        self._save_enabled = True
        self._ready = False
        if is_singularity_model(settings.qwen_model):
            self._singularity_model_id = settings.qwen_model
            self._singularity_speculative = _clamp_singularity_speculative(
                _singularity_speculatives_for(settings.qwen_model, settings.qwen_quant),
                settings.qwen_speculative,
            )
            initial_standard_spec = QWEN_SPEC_NONE
        else:
            self._singularity_model_id = _DEFAULT_SINGULARITY_MODEL.id
            self._singularity_speculative = _DEFAULT_SINGULARITY_MODEL.default_speculative
            initial_standard_spec = (
                settings.qwen_speculative
                if settings.qwen_speculative in STANDARD_QWEN_SPECULATIVE_MODES
                else QWEN_SPEC_NONE
            )
        self._singularity_deck_visible = False
        self._flow_options = {self._texts[flow]: flow for flow in (FLOW_PIVOT, FLOW_NLLB_VINAI, FLOW_DIRECT)}
        self._backend_options = {
            self._texts["qwen_backend_auto"]: QWEN_BACKEND_AUTO,
            self._texts["qwen_backend_vulkan"]: QWEN_BACKEND_VULKAN,
            self._texts["qwen_backend_cuda"]: QWEN_BACKEND_CUDA,
        }
        self._singularity_model_options = {spec.label: spec.id for spec in SINGULARITY_MODELS}
        initial_sing_spec = singularity_model_spec(self._singularity_model_id) or _DEFAULT_SINGULARITY_MODEL
        initial_sing_quant = (
            settings.qwen_quant
            if is_singularity_model(settings.qwen_model) and settings.qwen_quant in initial_sing_spec.quants
            else initial_sing_spec.default_quant
        )
        self._singularity_spec_options = {
            self._spec_label_for(code): code for code in initial_sing_spec.speculatives_for(initial_sing_quant)
        }

        self.title(self._texts["title"])
        self.transient(parent)
        self.resizable(False, False)
        self.configure(fg_color="#181825")
        self.bind("<Escape>", lambda _event: self.destroy())

        self._content = content = ctk.CTkFrame(self, fg_color="transparent", width=436)
        content.pack(padx=18, pady=10, fill="both", expand=True)
        self._header = ctk.CTkFrame(content, fg_color="transparent")
        self._header.pack(fill="x", pady=(0, 6))
        self.title_label = ctk.CTkLabel(self._header, text=self._texts["title"], font=ctk.CTkFont(size=18, weight="bold"))
        self.title_label.pack(side="left")
        self.version_label = ctk.CTkLabel(
            self._header,
            text=f"v{display_version(root)}",
            font=ctk.CTkFont(size=11),
            text_color="#9399b2",
            fg_color="#242438",
            corner_radius=6,
            padx=7,
            pady=1,
        )
        self.version_label.pack(side="right", pady=(2, 0))

        self._footer = ctk.CTkFrame(content, fg_color="transparent")
        self._footer.pack(side="bottom", fill="x", pady=(6, 0))
        self.guide = ctk.CTkLabel(self._footer, text=self._texts["guide"], text_color="#bac2de")
        self.guide.pack(anchor="w", pady=(0, 2))
        self.status = ctk.CTkLabel(self._footer, text="", anchor="w", justify="left", wraplength=425)
        self.save_button = ctk.CTkButton(
            self._footer, text=self._texts["save"], text_color_disabled="#6c7086", command=self._save,
        )
        self.save_button.pack(fill="x")

        self._body_host = ctk.CTkFrame(content, fg_color="transparent")
        self._body_host.pack(fill="both", expand=True)
        self._body_canvas = Canvas(self._body_host, bg="#181825", highlightthickness=0, bd=0)
        self._body_canvas.pack(side="left", fill="both", expand=True)
        self._body = body = ctk.CTkFrame(self._body_canvas, fg_color="transparent", width=436)
        self._body_window_id = self._body_canvas.create_window((0, 0), window=body, anchor="nw")
        self._body_scrollbar = ctk.CTkScrollbar(self._body_host, command=self._body_canvas.yview)
        self._body_canvas.configure(yscrollcommand=self._body_scrollbar.set)

        self.levels = ctk.CTkFrame(body, fg_color=_STANDARD.surface, border_width=1, corner_radius=8)
        self.levels.pack(fill="x", pady=(2, 6))
        self.slider = PresetSlider(
            self.levels, stop_count=len(_PRESET_NAMES), initial_index=_initial_preset_index(settings),
            command=self._choose_preset,
            animation_enabled=settings.settings_interface == INTERFACE_ADVANCED and settings.animation_enabled,
        )
        self.slider.pack(fill="x", padx=10, pady=(6, 0))
        labels = ctk.CTkFrame(self.levels, fg_color="transparent")
        labels.pack(fill="x", padx=8)
        self.preset_buttons = []
        for index, name in enumerate(_PRESET_NAMES):
            labels.grid_columnconfigure(index, weight=1)
            button = ctk.CTkButton(
                labels, text=name, width=44, height=26, fg_color="transparent", hover_color="#313244",
                text_color="#cdd6f4", command=lambda index=index: self._choose_preset(index),
            )
            button.grid(row=0, column=index, sticky="ew", padx=1)
            self.preset_buttons.append(button)

        self.level_divider = ctk.CTkFrame(self.levels, height=1, fg_color=_STANDARD.border)
        self.level_divider.pack(fill="x", padx=14, pady=(6, 3))
        self.preset_name = ctk.CTkLabel(self.levels, height=20, font=ctk.CTkFont(size=15, weight="bold"), text="")
        self.preset_name.pack(anchor="w", padx=14)
        self.summary = ctk.CTkLabel(self.levels, text="", text_color="#bac2de", justify="left", wraplength=405)
        self.summary.pack(anchor="w", padx=14, pady=(0, 6))

        self.singularity_deck = ctk.CTkFrame(self.levels, fg_color="transparent")
        self._sing_deck_divider = ctk.CTkFrame(self.singularity_deck, height=1, fg_color=_STANDARD.border)
        self._sing_deck_divider.pack(fill="x", pady=(0, 6))
        sing_grid = ctk.CTkFrame(self.singularity_deck, fg_color="transparent")
        sing_grid.pack(fill="x")
        sing_grid.grid_columnconfigure(0, weight=1, uniform="sing")
        sing_grid.grid_columnconfigure(1, weight=1, uniform="sing")
        caption_font = ctk.CTkFont(size=11)

        sing_model_cell = ctk.CTkFrame(sing_grid, fg_color="transparent")
        sing_model_cell.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 5))
        sing_model_lbl = ctk.CTkLabel(sing_model_cell, text=self._texts["singularity_model"], font=caption_font, height=16)
        sing_model_lbl.pack(anchor="w")
        self._muted_labels.append(sing_model_lbl)
        self.sing_model_menu = ctk.CTkOptionMenu(
            sing_model_cell, values=list(self._singularity_model_options), height=26,
            command=self._on_singularity_model_change,
        )
        self.sing_model_menu.set(initial_sing_spec.label)
        self.sing_model_menu.pack(fill="x", pady=(2, 0))

        sing_quant_cell = ctk.CTkFrame(sing_grid, fg_color="transparent")
        sing_quant_cell.grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=(0, 5))
        sing_quant_lbl = ctk.CTkLabel(sing_quant_cell, text=self._texts["qwen_quant"], font=caption_font, height=16)
        sing_quant_lbl.pack(anchor="w")
        self._muted_labels.append(sing_quant_lbl)
        self.sing_quant_menu = ctk.CTkOptionMenu(
            sing_quant_cell, values=list(initial_sing_spec.quants), height=26,
            command=self._on_singularity_quant_change,
        )
        self.sing_quant_menu.set(initial_sing_quant)
        self.sing_quant_menu.pack(fill="x", pady=(2, 0))

        sing_spec_cell = ctk.CTkFrame(sing_grid, fg_color="transparent")
        sing_spec_cell.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=(0, 5))
        sing_spec_lbl = ctk.CTkLabel(sing_spec_cell, text=self._texts["qwen_speculative"], font=caption_font, height=16)
        sing_spec_lbl.pack(anchor="w")
        self._muted_labels.append(sing_spec_lbl)
        self.sing_spec_menu = ctk.CTkOptionMenu(
            sing_spec_cell, values=list(self._singularity_spec_options), height=26,
            command=self._on_singularity_spec_change,
        )
        self.sing_spec_menu.set(_label_for(self._singularity_spec_options, self._singularity_speculative))
        self.sing_spec_menu.pack(fill="x", pady=(2, 0))

        sing_backend_cell = ctk.CTkFrame(sing_grid, fg_color="transparent")
        sing_backend_cell.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(0, 5))
        sing_backend_lbl = ctk.CTkLabel(sing_backend_cell, text=self._texts["qwen_backend"], font=caption_font, height=16)
        sing_backend_lbl.pack(anchor="w")
        self._muted_labels.append(sing_backend_lbl)
        self.sing_backend_menu = ctk.CTkOptionMenu(
            sing_backend_cell, values=list(self._backend_options), height=26,
            command=self._on_singularity_backend_change,
        )
        self.sing_backend_menu.set(_label_for(self._backend_options, settings.qwen_backend))
        self.sing_backend_menu.pack(fill="x", pady=(2, 0))

        sing_temp_row = ctk.CTkFrame(self.singularity_deck, fg_color="transparent")
        sing_temp_row.pack(fill="x", pady=(1, 4))
        sing_temp_lbl = ctk.CTkLabel(sing_temp_row, text=self._texts["qwen_temperature"], height=20)
        sing_temp_lbl.pack(side="left")
        self._primary_labels.append(sing_temp_lbl)
        self.sing_temp_value = ctk.CTkLabel(
            sing_temp_row, text=f"{settings.qwen_temperature:.1f}", width=32, anchor="e",
        )
        self.sing_temp_value.pack(side="right")
        self._primary_labels.append(self.sing_temp_value)
        self.sing_temp_slider = ctk.CTkSlider(
            sing_temp_row, from_=QWEN_TEMPERATURE_MIN, to=QWEN_TEMPERATURE_MAX,
            number_of_steps=15, width=116, height=16, command=self._on_singularity_temp_change,
        )
        self.sing_temp_slider.set(settings.qwen_temperature)
        self.sing_temp_slider.pack(side="right", padx=(0, 6))

        sing_rule_row = ctk.CTkFrame(self.singularity_deck, fg_color="transparent")
        sing_rule_row.pack(fill="x", pady=(0, 2))
        self.sing_rule_label = ctk.CTkLabel(sing_rule_row, text="", anchor="w")
        self.sing_rule_label.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._muted_labels.append(self.sing_rule_label)
        self.sing_manage_rules_button = ctk.CTkButton(
            sing_rule_row, text=self._texts["manage_rules"], width=124, height=26, command=self._manage_rules,
        )
        self.sing_manage_rules_button.pack(side="right")

        interface_row = ctk.CTkFrame(body, fg_color="transparent")
        interface_row.pack(fill="x", pady=(0, 5))
        interface_label = ctk.CTkLabel(interface_row, text=self._texts["interface"])
        interface_label.pack(side="left")
        self._primary_labels.append(interface_label)
        self._interface_options = {
            self._texts["minimal_interface"]: INTERFACE_MINIMAL,
            self._texts["advanced_interface"]: INTERFACE_ADVANCED,
        }
        self.interface_menu = ctk.CTkOptionMenu(
            interface_row, values=list(self._interface_options), width=136, height=26, command=self._update_selection,
        )
        self.interface_menu.set(_label_for(self._interface_options, settings.settings_interface))
        self.interface_menu.pack(side="right")

        color_row = ctk.CTkFrame(body, fg_color="transparent")
        color_row.pack(fill="x", pady=(0, 5))
        color_label = ctk.CTkLabel(color_row, text=self._texts["translation_color"])
        color_label.pack(side="left")
        self._primary_labels.append(color_label)
        self.translation_color_reset = ctk.CTkButton(
            color_row, width=68, height=26, text=self._texts["default_color"], command=self._reset_translation_color,
        )
        self.translation_color_reset.pack(side="right")
        self.translation_color_button = ctk.CTkButton(
            color_row, width=76, height=26, text=self._texts["choose_color"], command=self._choose_translation_color,
        )
        self.translation_color_button.pack(side="right", padx=6)
        self._translation_color_swatch = ctk.CTkLabel(color_row, width=20, height=20, text="", corner_radius=4)
        self._translation_color_swatch.pack(side="right")
        self._set_translation_color(settings.translation_color)

        font_scale_row = ctk.CTkFrame(body, fg_color="transparent")
        font_scale_row.pack(fill="x", pady=(0, 5))
        font_scale_label = ctk.CTkLabel(font_scale_row, text=self._texts["overlay_font_scale"])
        font_scale_label.pack(side="left")
        self._primary_labels.append(font_scale_label)
        scale_choices = [
            f"{value}%" for value in range(OVERLAY_FONT_SCALE_MIN, OVERLAY_FONT_SCALE_MAX + 1, 10)
        ]
        current_scale = f"{settings.overlay_font_scale}%"
        if current_scale not in scale_choices:
            scale_choices = sorted({*scale_choices, current_scale}, key=lambda item: int(item.rstrip("%")))
        self.font_scale_menu = ctk.CTkOptionMenu(
            font_scale_row, values=scale_choices, width=136, height=26, command=self._update_selection,
        )
        self.font_scale_menu.set(current_scale)
        self.font_scale_menu.pack(side="right")

        bg_opacity_row = ctk.CTkFrame(body, fg_color="transparent")
        bg_opacity_row.pack(fill="x", pady=(0, 5))
        bg_opacity_label = ctk.CTkLabel(bg_opacity_row, text=self._texts["overlay_bg_opacity"])
        bg_opacity_label.pack(side="left")
        self._primary_labels.append(bg_opacity_label)
        self.bg_opacity_value = ctk.CTkLabel(
            bg_opacity_row, text=f"{settings.overlay_bg_opacity}%", width=36, anchor="e",
        )
        self.bg_opacity_value.pack(side="right")
        self._primary_labels.append(self.bg_opacity_value)
        self.bg_opacity_slider = ctk.CTkSlider(
            bg_opacity_row, from_=OVERLAY_BG_OPACITY_MIN, to=OVERLAY_BG_OPACITY_MAX,
            number_of_steps=20, width=100, height=16, command=self._on_bg_opacity_change,
        )
        self.bg_opacity_slider.set(settings.overlay_bg_opacity)
        self.bg_opacity_slider.pack(side="right", padx=(0, 6))

        outline_row = ctk.CTkFrame(body, fg_color="transparent")
        outline_row.pack(fill="x", pady=(0, 5))
        outline_label = ctk.CTkLabel(outline_row, text=self._texts["overlay_text_outline"])
        outline_label.pack(side="left")
        self._primary_labels.append(outline_label)
        self.text_outline_switch = ctk.CTkSwitch(
            outline_row, text="", width=42, switch_width=36, switch_height=18,
            command=self._update_selection,
        )
        if settings.overlay_text_outline:
            self.text_outline_switch.select()
        self.text_outline_switch.pack(side="right")

        idle_timeout_row = ctk.CTkFrame(body, fg_color="transparent")
        idle_timeout_row.pack(fill="x", pady=(0, 2))
        idle_timeout_label = ctk.CTkLabel(
            idle_timeout_row, text=self._texts["overlay_idle_timeout"], wraplength=250,
        )
        idle_timeout_label.pack(side="left")
        self._primary_labels.append(idle_timeout_label)
        self._idle_timeout_text = StringVar(self, str(settings.overlay_idle_timeout_ms))
        self.idle_timeout_entry = ctk.CTkEntry(
            idle_timeout_row, width=100, height=26, textvariable=self._idle_timeout_text,
        )
        self.idle_timeout_entry.pack(side="right")
        idle_timeout_hint = ctk.CTkLabel(
            body, text=self._texts["overlay_idle_timeout_hint"], text_color="#bac2de",
        )
        idle_timeout_hint.pack(anchor="w", pady=(0, 3))
        self._muted_labels.append(idle_timeout_hint)

        crop_row, self.crop_count_menu = self._numeric_row(body, "crop_count", settings.crop_count, (1, 2, 3))
        crop_row.pack(fill="x", pady=(0, 5))
        delay_row = ctk.CTkFrame(body, fg_color="transparent")
        delay_row.pack(fill="x", pady=(0, 2))
        delay_label = ctk.CTkLabel(delay_row, text=self._texts["post_translation_delay"], wraplength=250)
        delay_label.pack(side="left")
        self._primary_labels.append(delay_label)
        self._delay_text = StringVar(self, str(settings.post_translation_delay_ms))
        self.delay_entry = ctk.CTkEntry(delay_row, width=100, height=26, textvariable=self._delay_text)
        self.delay_entry.pack(side="right")
        delay_hint = ctk.CTkLabel(body, text=self._texts["delay_hint"], text_color="#bac2de")
        delay_hint.pack(anchor="w", pady=(0, 3))
        self._muted_labels.append(delay_hint)
        self.history_row = ctk.CTkFrame(body, fg_color="transparent")
        history_label = ctk.CTkLabel(self.history_row, text=self._texts["history_turns"])
        history_label.pack(side="left")
        self._primary_labels.append(history_label)
        self._history_text = StringVar(self, str(settings.history_turns))
        self.history_entry = ctk.CTkEntry(self.history_row, width=136, height=26, textvariable=self._history_text)
        self.history_entry.pack(side="right")

        self.animation_switch = ctk.CTkSwitch(body, text="Animation", command=self._update_selection)
        if settings.animation_enabled:
            self.animation_switch.select()
        self.advanced_button = ctk.CTkButton(
            body, text=f"▸ {self._texts['advanced']}", anchor="w", fg_color="#313244",
            hover_color="#45475a", height=26, command=self._toggle_advanced,
        )
        self.advanced_button.pack(fill="x")
        self.advanced_frame = ctk.CTkFrame(body, fg_color="transparent")
        self.advanced_scroll = ctk.CTkScrollableFrame(self.advanced_frame, fg_color="transparent")
        self.advanced_scroll.pack(fill="x")
        self.det_menu = self._model_menu(self.advanced_scroll, "det", settings.det, _OCR_OPTIONS)
        self.rec_menu = self._model_menu(self.advanced_scroll, "rec", settings.rec, _OCR_OPTIONS)
        self.flow_menu = self._model_menu(self.advanced_scroll, "flow", settings.flow, self._flow_options)
        self.pivot_frame = ctk.CTkFrame(self.advanced_scroll, fg_color="transparent")
        self.ja_menu = self._model_menu(self.pivot_frame, "ja_model", settings.ja_model, _JA_OPTIONS)
        self.context_frame = ctk.CTkFrame(self.advanced_scroll, fg_color="transparent")
        self.context_label = ctk.CTkLabel(self.context_frame, text="")
        self.context_label.pack(anchor="w", pady=(8, 2))
        self.context_text = StringVar(self, str(settings.qwen_context))
        self.context_entry = ctk.CTkEntry(self.context_frame, textvariable=self.context_text)
        self.context_entry.pack(fill="x")
        self._quant_row = quant_row = ctk.CTkFrame(self.context_frame, fg_color="transparent")
        quant_row.pack(fill="x", pady=(8, 0))
        quant_label = ctk.CTkLabel(quant_row, text=self._texts["qwen_quant"])
        quant_label.pack(side="left")
        self._field_labels["qwen_quant"] = quant_label
        self.quant_menu = ctk.CTkOptionMenu(
            quant_row, values=list(_qwen_quants_for(self._qwen_model)), width=136, command=self._update_selection,
        )
        self.quant_menu.set(settings.qwen_quant)
        self.quant_menu.pack(side="right")
        self._backend_row = backend_row = ctk.CTkFrame(self.context_frame, fg_color="transparent")
        backend_row.pack(fill="x", pady=(8, 0))
        backend_label = ctk.CTkLabel(backend_row, text=self._texts["qwen_backend"])
        backend_label.pack(side="left")
        self._field_labels["qwen_backend"] = backend_label
        self.backend_menu = ctk.CTkOptionMenu(
            backend_row, values=list(self._backend_options), width=176, command=self._update_selection,
        )
        self.backend_menu.set(_label_for(self._backend_options, settings.qwen_backend))
        self.backend_menu.pack(side="right")
        speculative_row = ctk.CTkFrame(self.context_frame, fg_color="transparent")
        speculative_row.pack(fill="x", pady=(8, 0))
        speculative_label = ctk.CTkLabel(speculative_row, text=self._texts["qwen_speculative"])
        speculative_label.pack(side="left")
        self._field_labels["qwen_speculative"] = speculative_label
        self._speculative_options = {
            self._texts["qwen_spec_none"]: QWEN_SPEC_NONE,
            self._texts["qwen_spec_dflash"]: QWEN_SPEC_DFLASH,
            self._texts["qwen_spec_eagle3_v1"]: QWEN_SPEC_EAGLE3_V1,
            self._texts["qwen_spec_eagle3_v2"]: QWEN_SPEC_EAGLE3_V2,
            self._texts["qwen_spec_eagle3_v3"]: QWEN_SPEC_EAGLE3_V3,
        }
        self.speculative_menu = ctk.CTkOptionMenu(
            speculative_row, values=list(self._speculative_options), width=176, command=self._update_selection,
        )
        self.speculative_menu.set(_label_for(self._speculative_options, initial_standard_spec))
        self.speculative_menu.pack(side="right")
        self.speculative_hint = ctk.CTkLabel(
            self.context_frame, text="", text_color="#bac2de",
            anchor="w", justify="left", wraplength=380,
        )
        self._muted_labels.append(self.speculative_hint)
        self._speculative_row = speculative_row
        self._temperature_row = temperature_row = ctk.CTkFrame(self.context_frame, fg_color="transparent")
        temperature_row.pack(fill="x", pady=(8, 0))
        temperature_label = ctk.CTkLabel(temperature_row, text=self._texts["qwen_temperature"])
        temperature_label.pack(side="left")
        self._field_labels["qwen_temperature"] = temperature_label
        self.temperature_value = ctk.CTkLabel(
            temperature_row, text=f"{settings.qwen_temperature:.1f}", width=32, anchor="e",
        )
        self.temperature_value.pack(side="right")
        self._primary_labels.append(self.temperature_value)
        self.temperature_slider = ctk.CTkSlider(
            temperature_row, from_=QWEN_TEMPERATURE_MIN, to=QWEN_TEMPERATURE_MAX,
            number_of_steps=15, width=108, height=16, command=self._on_temperature_change,
        )
        self.temperature_slider.set(settings.qwen_temperature)
        self.temperature_slider.pack(side="right", padx=(0, 6))
        self.temperature_hint = ctk.CTkLabel(
            self.context_frame, text=self._texts["qwen_temperature_hint"], text_color="#bac2de",
            anchor="w", justify="left", wraplength=380,
        )
        self.temperature_hint.pack(fill="x", pady=(2, 0))
        self._muted_labels.append(self.temperature_hint)
        self._qwen_toggles_row = toggles = ctk.CTkFrame(self.context_frame, fg_color="transparent")
        toggles.pack(fill="x", pady=(8, 0))
        self.thinking_checkbox = ctk.CTkCheckBox(
            toggles, text=self._texts["qwen_thinking"], command=self._update_selection,
        )
        self.thinking_checkbox.pack(side="left")
        self.vision_checkbox = ctk.CTkCheckBox(
            toggles, text=self._texts["qwen_vision"], command=self._update_selection,
        )
        self.vision_checkbox.pack(side="left")
        if settings.qwen_thinking:
            self.thinking_checkbox.select()
        if settings.qwen_vision:
            self.vision_checkbox.select()
        self.vision_hint = ctk.CTkLabel(
            self.context_frame, text=self._texts["qwen_vision_hint"], text_color="#bac2de",
            anchor="w", justify="left", wraplength=380,
        )
        self._muted_labels.append(self.vision_hint)
        self.vision_fast_checkbox = ctk.CTkCheckBox(
            self.context_frame, text=self._texts["qwen_vision_fast"], command=self._update_selection,
        )
        if settings.qwen_vision_fast:
            self.vision_fast_checkbox.select()
        self.active_rule_label = ctk.CTkLabel(self.context_frame, text="", anchor="w", wraplength=380)
        self.active_rule_label.pack(fill="x", pady=(8, 2))
        self._shared_rule_hint = shared_rule_hint = ctk.CTkLabel(
            self.context_frame, text=self._texts["shared_rule_hint"], text_color="#bac2de",
            anchor="w", justify="left", wraplength=380,
        )
        shared_rule_hint.pack(fill="x", pady=(0, 4))
        self._muted_labels.extend((shared_rule_hint, self.guide))
        self.manage_rules_button = ctk.CTkButton(self.context_frame, text=self._texts["manage_rules"], command=self._manage_rules)
        self.manage_rules_button.pack(fill="x")
        self._update_rule_label()

        self.game_dictionary_switch = None
        self.game_dictionary_button = None
        self.speaker_boxes_button = None
        self.game_script_switch = None
        self.game_script_button = None
        if on_dictionary is not None:
            from frontend.live.game_dictionary_window import LABELS as DICTIONARY_LABELS, SPEAKER_BOX_LABELS

            dictionary_texts = DICTIONARY_LABELS[language]
            self.game_dictionary_switch = ctk.CTkSwitch(
                self.advanced_scroll, text=dictionary_texts["enabled"], command=self._sync_game_dictionary_button,
            )
            if settings.game_dictionary_enabled:
                self.game_dictionary_switch.select()
            self.game_dictionary_switch.pack(anchor="w", pady=(8, 0))
            self.game_dictionary_button = ctk.CTkButton(
                self.advanced_scroll, text=dictionary_texts["title"],
                command=lambda: _call_with_appearance(on_dictionary, self, appearance=self._child_appearance()),
            )
            if on_speaker_boxes is not None:
                self.speaker_boxes_button = ctk.CTkButton(
                    self.advanced_scroll, text=SPEAKER_BOX_LABELS[language]["title"],
                    command=lambda: _call_with_appearance(on_speaker_boxes, self, appearance=self._child_appearance()),
                )
            self._sync_game_dictionary_visibility()
        if on_script is not None:
            from frontend.live.game_dictionary_window import SCRIPT_LABELS

            script_texts = SCRIPT_LABELS[language]
            self.game_script_switch = ctk.CTkSwitch(
                self.advanced_scroll, text=script_texts["enabled"], command=self._sync_game_script_button,
            )
            if settings.game_script_enabled:
                self.game_script_switch.select()
            self.game_script_switch.pack(anchor="w", pady=(8, 0))
            self.game_script_button = ctk.CTkButton(
                self.advanced_scroll, text=script_texts["title"],
                command=lambda: _call_with_appearance(on_script, self, appearance=self._child_appearance()),
            )
            self._sync_game_script_visibility()
        self.text_hook_dual_streams_switch = ctk.CTkSwitch(
            self.advanced_scroll, text=self._texts["text_hook_dual_streams"], command=self._update_selection,
        )
        if settings.text_hook_dual_streams:
            self.text_hook_dual_streams_switch.select()
        self.text_hook_dual_streams_switch.pack(anchor="w", pady=(8, 0))
        if on_update is not None and (update_state := on_update("status")) is not None:
            from frontend.app_update import UpdateSettings

            self._update_settings = UpdateSettings(body, on_update, update_state)
            self._update_settings.pack(fill="x", pady=(6, 0))

        self.context_entry.bind("<KeyRelease>", self._update_selection)
        self.history_entry.bind("<KeyRelease>", self._update_selection)
        self.delay_entry.bind("<KeyRelease>", self._update_selection)
        self.idle_timeout_entry.bind("<KeyRelease>", self._update_selection)
        for text_var in (self.context_text, self._history_text, self._delay_text, self._idle_timeout_text):
            text_var.trace_add("write", lambda *_args: self._ready and self._update_selection())
        self.bind("<MouseWheel>", self._on_mousewheel, add="+")
        self.bind("<Map>", self._map_appearance, add="+")
        self.bind("<Unmap>", self._unmap_appearance, add="+")
        self._update_selection()

        self._fit_to_work_area(initial=True)
        self._ready = True
        self.grab_set()
        self.focus_set()

    def _sync_game_dictionary_visibility(self):
        if self.game_dictionary_switch is None:
            return
        if self.game_dictionary_switch.get() and self.game_dictionary_switch.winfo_manager():
            self.game_dictionary_button.pack(fill="x", pady=(4, 0), after=self.game_dictionary_switch)
            if self.speaker_boxes_button is not None:
                self.speaker_boxes_button.pack(fill="x", pady=(4, 0), after=self.game_dictionary_button)
        else:
            self.game_dictionary_button.pack_forget()
            if self.speaker_boxes_button is not None:
                self.speaker_boxes_button.pack_forget()

    def _sync_game_script_visibility(self):
        if self.game_script_switch is None:
            return
        if self.game_script_switch.get():
            self.game_script_button.pack(fill="x", pady=(4, 0), after=self.game_script_switch)
        else:
            self.game_script_button.pack_forget()

    def _sync_game_editor(self, active_switch, other_switch):
        if active_switch is not None and active_switch.get():
            if other_switch is not None and other_switch.get():
                other_switch.deselect()
        self._sync_game_dictionary_visibility()
        self._sync_game_script_visibility()
        if self._ready:
            self._update_selection()
            self._fit_to_work_area()

    def _sync_game_dictionary_button(self):
        self._sync_game_editor(self.game_dictionary_switch, self.game_script_switch)

    def _sync_game_script_button(self):
        self._sync_game_editor(self.game_script_switch, self.game_dictionary_switch)

    def _model_menu(self, parent, role, value, options):
        label = ctk.CTkLabel(parent, text=self._texts[role])
        label.pack(anchor="w", pady=(8, 2))
        self._field_labels[role] = label
        menu = ctk.CTkOptionMenu(parent, values=list(options), command=self._update_selection, width=380)
        menu.set(_label_for(options, value))
        menu.pack(fill="x")
        return menu

    def _numeric_row(self, parent, role, value, choices):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        label = ctk.CTkLabel(row, text=self._texts[role])
        label.pack(side="left")
        self._primary_labels.append(label)
        labels = [str(choice) for choice in choices]
        menu = ctk.CTkOptionMenu(row, values=labels, width=136, height=26, command=self._update_selection)
        menu.set(labels[choices.index(value)])
        menu.pack(side="right")
        return row, menu

    def _work_area(self, anchor=None):
        target = anchor or self
        if sys.platform == "win32":
            try:
                target.update_idletasks()
                hwnd = win32gui.GetAncestor(target.winfo_id(), win32con.GA_ROOT)
                monitor = win32api.MonitorFromWindow(hwnd, win32con.MONITOR_DEFAULTTONEAREST)
                return win32api.GetMonitorInfo(monitor)["Work"]
            except (OSError, RuntimeError, win32gui.error):
                pass
        return 0, 0, self.winfo_screenwidth(), max(480, self.winfo_screenheight() - 48)

    def _chrome_size(self):
        if sys.platform == "win32" and self.winfo_ismapped():
            try:
                hwnd = win32gui.GetAncestor(self.winfo_id(), win32con.GA_ROOT)
                left, top, right, bottom = win32gui.GetWindowRect(hwnd)
                _, _, cw, ch = win32gui.GetClientRect(hwnd)
                if right > left and bottom > top and cw > 0 and ch > 0:
                    return (right - left) - cw, (bottom - top) - ch
            except (OSError, RuntimeError, win32gui.error):
                pass
        return 16, 40

    @staticmethod
    def _widget_within(widget, ancestor) -> bool:
        while widget is not None:
            if widget is ancestor:
                return True
            widget = getattr(widget, "master", None)
        return False

    def _on_mousewheel(self, event):
        if not self._body_scrollbar.winfo_manager():
            return
        if self.advanced_frame.winfo_manager():
            pointer_widget = None
            if hasattr(event, "x_root") and hasattr(event, "y_root"):
                pointer_widget = self.winfo_containing(event.x_root, event.y_root)
            target = pointer_widget if pointer_widget is not None else getattr(event, "widget", None)
            if self._widget_within(target, self.advanced_scroll):
                return
        if event.delta:
            units = round(-event.delta / 120) or (-1 if event.delta > 0 else 1)
            self._body_canvas.yview_scroll(units, "units")

    def _fit_to_work_area(self, *, initial=False):
        self.update_idletasks()
        work_left, work_top, work_right, work_bottom = self._work_area(self._parent if initial else self)
        chrome_w, chrome_h = self._chrome_size()
        body_w = max(self._body.winfo_reqwidth(), round(self._body._apply_widget_scaling(436)))
        body_req_h = self._body.winfo_reqheight()
        self._body_canvas.itemconfigure(self._body_window_id, width=body_w)
        self._body_canvas.configure(scrollregion=(0, 0, body_w, body_req_h))

        fixed_client_h = (
            self._header.winfo_reqheight()
            + self._footer.winfo_reqheight()
            + round(self._content._apply_widget_scaling(32))
        )
        max_client_h = max(240, (work_bottom - work_top) - chrome_h - 8)
        max_body_h = max(120, max_client_h - fixed_client_h)
        overflow = body_req_h > max_body_h
        target_body_h = max_body_h if overflow else body_req_h
        if overflow and not self._body_scrollbar.winfo_manager():
            self._body_scrollbar.pack(side="right", fill="y", padx=(4, 0))
        elif not overflow and self._body_scrollbar.winfo_manager():
            self._body_scrollbar.pack_forget()
            self._body_canvas.yview_moveto(0.0)
        self._body_canvas.configure(width=body_w, height=target_body_h)

        self.update_idletasks()
        win_w = self.winfo_reqwidth() + chrome_w
        win_h = self.winfo_reqheight() + chrome_h
        if initial:
            x = self._parent.winfo_x() + 35
            y = self._parent.winfo_y() + 60
        else:
            x = self.winfo_x()
            y = self.winfo_y()
        x = max(work_left, min(x, work_right - win_w))
        y = max(work_top, min(y, work_bottom - win_h))
        self.geometry(f"+{x}+{y}")

    def destroy(self):
        self._cancel_appearance()
        super().destroy()

    def _map_appearance(self, event):
        if event.widget is self:
            if self._ready:
                self._fit_to_work_area()
            if self._appearance_animated and self._appearance not in (None, _STANDARD):
                self._schedule_appearance()

    def _unmap_appearance(self, event):
        if event.widget is self:
            self._cancel_appearance()

    def _cancel_appearance(self):
        if self._appearance_job is not None:
            self.after_cancel(self._appearance_job)
            self._appearance_job = None

    def _schedule_appearance(self):
        if self._appearance_job is None:
            self._appearance_job = self.after(85, self._animate_appearance)

    def _animate_appearance(self):
        self._appearance_job = None
        theme = self._appearance
        if not self.winfo_viewable() or not self._appearance_animated or theme is _STANDARD:
            return
        elapsed = monotonic() - self._appearance_started
        phase = elapsed * tau / 3
        self._paint_appearance_text(theme, phase, animated=True)
        self._schedule_appearance()

    def _child_appearance(self):
        return self._appearance if self._appearance not in (None, _STANDARD) else None

    def _paint_appearance_text(self, theme, phase=0.0, *, animated=False):
        headings = (self.title_label, self.preset_name)
        switches = tuple(
            w for w in (
                self.animation_switch, self.game_dictionary_switch,
                self.game_script_switch, self.text_hook_dual_streams_switch,
            ) if w is not None
        )
        fields = (self.advanced_button, *self._primary_labels, *self._field_labels.values(), self.context_label,
                  self.thinking_checkbox, self.vision_checkbox, *switches)
        actions = (
            self.translation_color_button, self.translation_color_reset,
            self.manage_rules_button, self.sing_manage_rules_button, self.save_button,
            *(w for w in (self.game_dictionary_button, self.speaker_boxes_button, self.game_script_button) if w is not None),
        )
        muted = tuple(self._muted_labels)
        if theme is _STANDARD:
            groups = (
                (headings + fields + actions + (self.active_rule_label,), theme.ink),
                ((self.summary, *muted), "#bac2de"),
                ((self.version_label,), "#9399b2"),
            )
            primary_color, muted_color = theme.ink, "#bac2de"
        elif not animated:
            primary_color = _static_text_color(theme)
            muted_color = _static_muted_color(theme)
            groups = (
                (headings + fields + actions + (self.active_rule_label,), primary_color),
                ((self.summary, *muted, self.version_label), muted_color),
            )
        else:
            groups = tuple(
                (widgets, _mix_colors(theme.ink, theme.highlight, (1 - cos(phase + offset)) / 2))
                for widgets, offset in (
                    (headings, 0.8), ((self.summary, self.active_rule_label, *muted, self.version_label), 1.8),
                    (fields, 0.0), (actions, 0.4),
                )
            )
            primary_color = groups[2][1]
            muted_color = groups[1][1]
        for widgets, color in groups:
            for widget in widgets:
                if widget.cget("text_color") != color:
                    widget.configure(text_color=color)
        if self._update_settings is not None:
            self._update_settings.apply_appearance(
                theme, text_color=primary_color, muted_color=muted_color, is_standard=theme is _STANDARD,
            )

    def _show_ultimate_sky(self, visible):
        if not visible:
            if self._ultimate_sky is not None:
                self._ultimate_sky.place_forget()
            return
        if self._ultimate_sky is None:
            with Image.open(ASSETS_DIR / "ultimate-preset-sky.png") as sky:
                image = ctk.CTkImage(sky.copy(), size=(166, 68))
            self._ultimate_sky = ctk.CTkLabel(self.levels, text="", image=image)
        self._ultimate_sky.place(relx=1, rely=1, x=-3, y=-3, anchor="se")
        self._ultimate_sky.lower(self.preset_name)
        self.summary.lift()

    def _apply_appearance(self, index, preset):
        name = _PRESET_NAMES[index]
        advanced = self._interface() == INTERFACE_ADVANCED
        if advanced:
            if not self.animation_switch.winfo_manager():
                self.animation_switch.pack(anchor="w", pady=(0, 5), before=self.advanced_button)
        else:
            self.animation_switch.pack_forget()
        animated = advanced and bool(self.animation_switch.get())
        theme = _PRESET_APPEARANCES.get(name, _STANDARD)
        self.slider.set_animation_enabled(animated)
        self.levels.configure(border_width=1)
        if animated or theme is not _STANDARD:
            if not self.level_divider.winfo_manager():
                before = self.preset_name if self.preset_name.winfo_manager() else self.summary
                self.level_divider.pack(fill="x", padx=14, pady=(8, 3), before=before)
        else:
            self.level_divider.pack_forget()
        if animated or not preset:
            if not self.preset_name.winfo_manager():
                self.preset_name.pack(anchor="w", padx=14, before=self.summary)
        else:
            self.preset_name.pack_forget()
        if theme is not self._appearance or animated != self._appearance_animated:
            self._appearance = theme
            self._appearance_animated = animated
            self._cancel_appearance()
            is_standard = theme is _STANDARD
            accent = theme.control if is_standard else theme.selected
            self.levels.configure(fg_color=theme.surface, border_color=theme.border)
            self.slider.set_surface_color(theme.surface)
            self.level_divider.configure(fg_color=theme.border)
            self._sing_deck_divider.configure(fg_color=theme.border)
            self._show_ultimate_sky(animated and theme is _PRESET_APPEARANCES["Ultimate"])
            for menu in (
                self.interface_menu, self.font_scale_menu, self.crop_count_menu,
                self.det_menu, self.rec_menu, self.flow_menu, self.ja_menu,
                self.quant_menu, self.backend_menu, self.speculative_menu,
                self.sing_model_menu, self.sing_quant_menu, self.sing_spec_menu, self.sing_backend_menu,
            ):
                menu.configure(
                    fg_color=theme.control, button_color=theme.hover,
                    button_hover_color=theme.selected, dropdown_hover_color=theme.control,
                )
            for entry in (self.context_entry, self.delay_entry, self.idle_timeout_entry, self.history_entry):
                entry.configure(border_color=theme.border)
            for button in (
                self.translation_color_button, self.translation_color_reset,
                self.manage_rules_button, self.sing_manage_rules_button, self.save_button,
                self.game_dictionary_button, self.speaker_boxes_button, self.game_script_button,
            ):
                if button is not None:
                    button.configure(fg_color=theme.control, hover_color=theme.hover)
            self.advanced_button.configure(
                fg_color="#313244" if is_standard else theme.surface,
                hover_color="#45475a" if is_standard else theme.selected,
                border_width=0 if is_standard else 1,
                border_color=theme.border,
            )
            for switch in (
                self.text_outline_switch, self.animation_switch,
                self.game_dictionary_switch, self.game_script_switch,
                self.text_hook_dual_streams_switch,
            ):
                if switch is not None:
                    switch.configure(progress_color=accent)
            for slider in (self.bg_opacity_slider, self.temperature_slider, self.sing_temp_slider):
                slider.configure(
                    progress_color=accent,
                    button_color=theme.control if is_standard else theme.border,
                    button_hover_color=theme.highlight,
                )
            for checkbox in (
                self.thinking_checkbox, self.vision_checkbox, self.vision_fast_checkbox,
            ):
                checkbox.configure(fg_color=accent, hover_color=theme.hover, border_color=theme.border)
            self.version_label.configure(fg_color=theme.surface)
            self._paint_appearance_text(theme, animated=animated)
            if animated and not is_standard:
                self._appearance_started = monotonic()
                if self.winfo_viewable():
                    self._schedule_appearance()
        preset_hover = "#313244" if theme is _STANDARD else theme.hover
        preset_text = "#cdd6f4" if theme is _STANDARD else _static_text_color(theme)
        for btn_name, button in zip(_PRESET_NAMES, self.preset_buttons):
            button.configure(
                fg_color=theme.selected if btn_name == preset else "transparent",
                hover_color=preset_hover,
                text_color=preset_text,
            )

    def _choose_preset(self, index):
        index = round(index)
        name = _PRESET_NAMES[index]
        self.slider.set(index)
        self._locked_flow = name in _LOCKED_FLOW_PRESETS
        if name == SINGULARITY_PRESET_NAME:
            spec = singularity_model_spec(self._singularity_model_id) or _DEFAULT_SINGULARITY_MODEL
            self._qwen_model = spec.id
            quants = list(spec.quants)
            if self.quant_menu.cget("values") != quants:
                self.quant_menu.configure(values=quants)
            self.quant_menu.set(spec.default_quant)
            self._singularity_speculative = _clamp_singularity_speculative(
                spec.speculatives_for(spec.default_quant), self._singularity_speculative,
            )
            sing_preset = PRESETS[SINGULARITY_PRESET_NAME]
            self.det_menu.set(_label_for(_OCR_OPTIONS, sing_preset.det))
            self.rec_menu.set(_label_for(_OCR_OPTIONS, sing_preset.rec))
            self.flow_menu.set(_label_for(self._flow_options, FLOW_DIRECT))
            self._update_selection()
            return
        preset = PRESETS[name]
        if preset.flow == FLOW_DIRECT:
            self._qwen_model = preset.qwen_model
            quants = list(_qwen_quants_for(self._qwen_model))
            if self.quant_menu.cget("values") != quants:
                self.quant_menu.configure(values=quants)
            self.quant_menu.set(preset.qwen_quant)
        self.det_menu.set(_label_for(_OCR_OPTIONS, preset.det))
        self.rec_menu.set(_label_for(_OCR_OPTIONS, preset.rec))
        self.flow_menu.set(_label_for(self._flow_options, preset.flow))
        if preset.flow == FLOW_PIVOT:
            self.ja_menu.set(_label_for(_JA_OPTIONS, preset.ja_model))
        self._update_selection()

    def _toggle_advanced(self):
        if self.advanced_frame.winfo_manager():
            self.advanced_frame.pack_forget()
            arrow = "▸"
        else:
            work_left, work_top, work_right, work_bottom = self._work_area()
            _, chrome_h = self._chrome_size()
            self.update_idletasks()
            collapsed_h = (
                self._header.winfo_reqheight()
                + self._body.winfo_reqheight()
                + self._footer.winfo_reqheight()
                + round(self._content._apply_widget_scaling(32))
            )
            available_height = (work_bottom - work_top) - chrome_h - collapsed_h - 16
            viewport_height = int(self.advanced_scroll._reverse_widget_scaling(available_height))
            self.advanced_scroll.configure(height=max(96, min(280, viewport_height)))
            self.advanced_frame.pack(fill="x", after=self.advanced_button)
            arrow = "▾"
        self.advanced_button.configure(text=f"{arrow} {self._texts['advanced']}")
        if self._ready:
            self._fit_to_work_area()

    def _on_bg_opacity_change(self, value):
        self.bg_opacity_value.configure(text=f"{round(value)}%")
        self._update_selection()

    def _on_temperature_change(self, value):
        norm = normalize_qwen_temperature(value)
        formatted = f"{norm:.1f}"
        self.temperature_value.configure(text=formatted)
        self.sing_temp_slider.set(norm)
        self.sing_temp_value.configure(text=formatted)
        self._update_selection()

    def _spec_label_for(self, code: str) -> str:
        return self._texts.get(f"qwen_spec_{code}", code)

    def _on_singularity_model_change(self, label):
        variant = self._singularity_model_options.get(label)
        spec = singularity_model_spec(variant) if variant else None
        if spec is None:
            return
        self._qwen_model = self._singularity_model_id = spec.id
        quants = list(spec.quants)
        if self.quant_menu.cget("values") != quants:
            self.quant_menu.configure(values=quants)
        if self.quant_menu.get() not in quants:
            self.quant_menu.set(spec.default_quant)
        allowed_specs = spec.speculatives_for(self.quant_menu.get())
        if self._singularity_speculative not in allowed_specs:
            self._singularity_speculative = _clamp_singularity_speculative(
                allowed_specs, spec.default_speculative,
            )
        self._update_selection()

    def _on_singularity_quant_change(self, quant):
        self.quant_menu.set(quant)
        self._singularity_speculative = _clamp_singularity_speculative(
            _singularity_speculatives_for(self._qwen_model, quant),
            self._singularity_speculative,
        )
        self._update_selection()

    def _on_singularity_spec_change(self, label):
        code = self._singularity_spec_options.get(label)
        if code is not None:
            self._singularity_speculative = code
            self._update_selection()

    def _on_singularity_backend_change(self, label):
        self.backend_menu.set(label)
        self._update_selection()

    def _on_singularity_temp_change(self, value):
        norm = normalize_qwen_temperature(value)
        formatted = f"{norm:.1f}"
        self.temperature_slider.set(norm)
        self.temperature_value.configure(text=formatted)
        self.sing_temp_value.configure(text=formatted)
        self._update_selection()

    def _sync_singularity_deck(self, direct):
        active = direct and is_singularity_model(self._qwen_model)
        if active:
            if not self.singularity_deck.winfo_manager():
                self.singularity_deck.pack(fill="x", padx=14, pady=(0, 8), after=self.summary)
            for widget in (
                self._quant_row, self._backend_row, self._speculative_row, self.speculative_hint,
                self._temperature_row, self.temperature_hint,
                self.active_rule_label, self._shared_rule_hint, self.manage_rules_button,
            ):
                if widget.winfo_manager():
                    widget.pack_forget()
            spec = singularity_model_spec(self._qwen_model) or _DEFAULT_SINGULARITY_MODEL
            self.sing_model_menu.set(spec.label)
            quants = list(spec.quants)
            if list(self.sing_quant_menu.cget("values")) != quants:
                self.sing_quant_menu.configure(values=quants)
            current_quant = self.quant_menu.get()
            self.sing_quant_menu.set(current_quant)
            allowed_specs = spec.speculatives_for(current_quant)
            spec_labels = [self._spec_label_for(code) for code in allowed_specs]
            self._singularity_spec_options = {
                self._spec_label_for(code): code for code in allowed_specs
            }
            if list(self.sing_spec_menu.cget("values")) != spec_labels:
                self.sing_spec_menu.configure(values=spec_labels)
            self._singularity_speculative = _clamp_singularity_speculative(
                allowed_specs, self._singularity_speculative,
            )
            self.sing_spec_menu.set(self._spec_label_for(self._singularity_speculative))
            self.sing_backend_menu.set(self.backend_menu.get())
            norm_temp = normalize_qwen_temperature(self.temperature_slider.get())
            self.sing_temp_slider.set(norm_temp)
            self.sing_temp_value.configure(text=f"{norm_temp:.1f}")
        else:
            if self.singularity_deck.winfo_manager():
                self.singularity_deck.pack_forget()
            if not self._quant_row.winfo_manager():
                self._quant_row.pack(fill="x", pady=(8, 0), after=self.context_entry)
                self._backend_row.pack(fill="x", pady=(8, 0), after=self._quant_row)
                self._speculative_row.pack(fill="x", pady=(8, 0), after=self._backend_row)
                self._temperature_row.pack(fill="x", pady=(8, 0), after=self._speculative_row)
                self.temperature_hint.pack(fill="x", pady=(2, 0), after=self._temperature_row)
            if not self.active_rule_label.winfo_manager():
                self.active_rule_label.pack(fill="x", pady=(8, 2))
                self._shared_rule_hint.pack(fill="x", pady=(0, 4), after=self.active_rule_label)
                self.manage_rules_button.pack(fill="x", after=self._shared_rule_hint)
        if active != self._singularity_deck_visible:
            self._singularity_deck_visible = active
            if self._ready:
                self._fit_to_work_area()

    def _history_value(self):
        try:
            value = int(self.history_entry.get())
        except ValueError:
            return None
        return value if valid_history_turns(value) else None

    def _choose_translation_color(self):
        _, color = askcolor(
            color=self._translation_color or DEFAULT_TRANSLATION_COLOR,
            parent=self, title=self._texts["translation_color"],
        )
        if color is not None:
            self._set_translation_color(color)
            self._update_selection()

    def _set_translation_color(self, color):
        self._translation_color = color
        self._translation_color_swatch.configure(fg_color=color or DEFAULT_TRANSLATION_COLOR)
        self.translation_color_reset.configure(state="normal" if color else "disabled")

    def _reset_translation_color(self):
        self._set_translation_color(None)
        self._update_selection()

    def _sync_qwen_options(self, flow):
        quants = list(_qwen_quants_for(self._qwen_model))
        if self.quant_menu.cget("values") != quants:
            self.quant_menu.configure(values=quants)
        if self.quant_menu.get() not in quants:
            spec = singularity_model_spec(self._qwen_model)
            self.quant_menu.set(spec.default_quant if spec is not None else DEFAULT_QWEN_QUANT)
        thinking_supported = flow != FLOW_DIRECT or _model_supports_thinking(self._qwen_model)
        thinking_state = "normal" if thinking_supported else "disabled"
        if self.thinking_checkbox.cget("state") != thinking_state:
            self.thinking_checkbox.configure(state=thinking_state)
        if not thinking_supported and self.thinking_checkbox.get():
            self.thinking_checkbox.deselect()
        vision_supported = flow == FLOW_DIRECT and _model_supports_vision(self._qwen_model)
        state = "normal" if vision_supported else "disabled"
        if self.vision_checkbox.cget("state") != state:
            self.vision_checkbox.configure(state=state)
        show_hint = flow == FLOW_DIRECT and not vision_supported
        if show_hint and not self.vision_hint.winfo_manager():
            self.vision_hint.pack(fill="x", after=self._qwen_toggles_row)
        elif not show_hint:
            self.vision_hint.pack_forget()
        if not vision_supported and self.vision_checkbox.get():
            self.vision_checkbox.deselect()
        using_vision = vision_supported and bool(self.vision_checkbox.get())
        script_on = self.game_script_switch is not None and bool(self.game_script_switch.get())
        if using_vision:
            if not self.vision_fast_checkbox.winfo_manager():
                anchor = self.vision_hint if self.vision_hint.winfo_manager() else self._qwen_toggles_row
                self.vision_fast_checkbox.pack(anchor="w", pady=(6, 0), after=anchor)
            fast_state = "disabled" if script_on else "normal"
            if self.vision_fast_checkbox.cget("state") != fast_state:
                self.vision_fast_checkbox.configure(state=fast_state)
            if script_on and self.vision_fast_checkbox.get():
                self.vision_fast_checkbox.deselect()
        else:
            if self.vision_fast_checkbox.get():
                self.vision_fast_checkbox.deselect()
            self.vision_fast_checkbox.pack_forget()

    def _selection(self):
        flow = self._flow_options[self.flow_menu.get()]
        self._sync_qwen_options(flow)
        try:
            delay = int(self.delay_entry.get())
        except ValueError:
            return None
        if not valid_post_translation_delay(delay):
            return None
        try:
            idle_timeout = int(self.idle_timeout_entry.get())
        except ValueError:
            return None
        if not valid_overlay_idle_timeout(idle_timeout):
            return None
        history = self._history_value()
        if history is None:
            if flow == FLOW_DIRECT:
                return None
            history = self._original.history_turns
        try:
            context = int(self.context_text.get())
        except ValueError:
            context = 0
        if not QWEN_CONTEXT_MIN <= context <= QWEN_CONTEXT_MAX:
            if flow == FLOW_DIRECT:
                return None
            context = self._original.qwen_context
        sing_active = is_singularity_model(self._qwen_model)
        if flow == FLOW_DIRECT and sing_active:
            if self._qwen_model not in QWEN_MODEL_LABELS:
                return None
            qwen_model = self._qwen_model
            qwen_quant = self.quant_menu.get()
            self._singularity_speculative = _clamp_singularity_speculative(
                _singularity_speculatives_for(qwen_model, qwen_quant),
                self._singularity_speculative,
            )
            qwen_speculative = self._singularity_speculative
        elif sing_active:
            qwen_model = self._original.qwen_model
            qwen_quant = self._original.qwen_quant
            qwen_speculative = self._speculative_options[self.speculative_menu.get()]
        else:
            qwen_model = self._qwen_model
            qwen_quant = self.quant_menu.get()
            qwen_speculative = self._speculative_options[self.speculative_menu.get()]
        using_vision = flow == FLOW_DIRECT and bool(self.vision_checkbox.get())
        game_dictionary_enabled = (
            False if using_vision
            else (
                bool(self.game_dictionary_switch.get()) if self.game_dictionary_switch is not None
                else self._original.game_dictionary_enabled
            )
        )
        game_script_enabled = (
            bool(self.game_script_switch.get()) if self.game_script_switch is not None
            else self._original.game_script_enabled
        )
        if self.game_dictionary_switch is None and game_script_enabled:
            game_dictionary_enabled = False
        if self.game_script_switch is None and game_dictionary_enabled:
            game_script_enabled = False
        return replace(
            self._original, det=_OCR_OPTIONS[self.det_menu.get()], rec=_OCR_OPTIONS[self.rec_menu.get()],
            ja_model=_JA_OPTIONS[self.ja_menu.get()], flow=flow, qwen_context=context,
            qwen_rule=self._selected_rule, qwen_model=qwen_model,
            qwen_quant=qwen_quant,
            qwen_thinking=bool(self.thinking_checkbox.get()),
            qwen_vision=using_vision,
            qwen_vision_fast=using_vision and bool(self.vision_fast_checkbox.get()) and not game_script_enabled,
            qwen_temperature=normalize_qwen_temperature(self.temperature_slider.get()),
            qwen_backend=self._backend_options[self.backend_menu.get()],
            qwen_speculative=qwen_speculative,
            game_dictionary_enabled=game_dictionary_enabled,
            game_script_enabled=game_script_enabled,
            animation_enabled=bool(self.animation_switch.get()),
            settings_interface=self._interface(),
            crop_count=int(self.crop_count_menu.get()),
            history_turns=history,
            post_translation_delay_ms=delay,
            translation_color=self._translation_color,
            overlay_font_scale=int(self.font_scale_menu.get().rstrip("%")),
            overlay_bg_opacity=round(self.bg_opacity_slider.get()),
            overlay_text_outline=bool(self.text_outline_switch.get()),
            overlay_idle_timeout_ms=idle_timeout,
            text_hook_dual_streams=bool(self.text_hook_dual_streams_switch.get()),
        )

    def _interface(self):
        return self._interface_options[self.interface_menu.get()]

    def _update_rule_label(self):
        name = self._selected_rule.name if self._selected_rule else self._texts["no_rule"]
        text = self._texts["active_rule"].format(name=name)
        self.active_rule_label.configure(text=text)
        if hasattr(self, "sing_rule_label"):
            self.sing_rule_label.configure(text=text)

    def _select_rule(self, rule):
        self._selected_rule = rule
        self._update_rule_label()
        self._update_selection()

    def _rule_deleted(self, slot_id):
        updated = self._original.without_qwen_rule(slot_id)
        if updated != self._original:
            self._original = updated
            self._on_save(updated)
        if self._on_rules_changed is not None:
            self._on_rules_changed()

    def _rule_updated(self, rule):
        if self._selected_rule is not None and self._selected_rule.id == rule.id:
            self._selected_rule = rule
            self._update_rule_label()
        updated = self._original.with_synced_qwen_rule(rule)
        if updated != self._original:
            self._original = updated
            self._on_save(updated)
        if self._on_rules_changed is not None:
            self._on_rules_changed()

    def _manage_rules(self):
        if self._rules_window is not None and self._rules_window.winfo_exists():
            self._rules_window.focus_set()
            return
        window = QwenRulesWindow(
            self, self._root_path, self._language, self._selected_rule, self._select_rule,
            on_delete=self._rule_deleted, on_update=self._rule_updated, appearance=self._child_appearance(),
        )
        self._rules_window = window
        if self._on_auxiliary_window is not None and self._on_auxiliary_window(window) is False:
            self._rules_window = None

    def _show_status(self, message="", color="#f9e2af"):
        self.status.configure(text=message, text_color=color)
        if message:
            self.status.pack(fill="x", before=self.save_button, pady=(0, 6))
        else:
            self.status.pack_forget()
        if self._ready:
            self._fit_to_work_area()

    def _update_selection(self, _event=None):
        flow = self._flow_options[self.flow_menu.get()]
        direct = flow == FLOW_DIRECT
        if direct and not self.history_row.winfo_manager():
            self.history_row.pack(fill="x", pady=(0, 5), before=self.advanced_button)
        elif not direct:
            self.history_row.pack_forget()
        for frame, visible in ((self.context_frame, direct), (self.pivot_frame, flow == FLOW_PIVOT)):
            if visible:
                frame.pack(fill="x")
            else:
                frame.pack_forget()
        settings = self._selection()
        using_vision = direct and bool(self.vision_checkbox.get())
        if using_vision:
            for widget in (self._field_labels["det"], self.det_menu, self._field_labels["rec"], self.rec_menu):
                widget.pack_forget()
            if self.game_dictionary_switch is not None:
                if self.game_dictionary_switch.get():
                    self.game_dictionary_switch.deselect()
                self.game_dictionary_switch.pack_forget()
                self._sync_game_dictionary_visibility()
        else:
            if not self.det_menu.winfo_manager():
                flow_label = self._field_labels["flow"]
                self._field_labels["det"].pack(anchor="w", pady=(8, 2), before=flow_label)
                self.det_menu.pack(fill="x", before=flow_label)
                self._field_labels["rec"].pack(anchor="w", pady=(8, 2), before=flow_label)
                self.rec_menu.pack(fill="x", before=flow_label)
            if self.game_dictionary_switch is not None and not self.game_dictionary_switch.winfo_manager():
                before_switch = self.game_script_switch or self.text_hook_dual_streams_switch
                if before_switch is not None:
                    self.game_dictionary_switch.pack(anchor="w", pady=(8, 0), before=before_switch)
                else:
                    self.game_dictionary_switch.pack(anchor="w", pady=(8, 0))
                self._sync_game_dictionary_visibility()
        self.bg_opacity_value.configure(text=f"{round(self.bg_opacity_slider.get())}%")
        norm_temp = normalize_qwen_temperature(self.temperature_slider.get())
        self.temperature_value.configure(text=f"{norm_temp:.1f}")
        self.sing_temp_value.configure(text=f"{norm_temp:.1f}")
        qwen_label = f"{_QWEN_MODEL_NAMES[self._qwen_model]} {self.quant_menu.get()}"
        self.context_label.configure(text=self._texts["context"].format(model=qwen_label))
        sing_direct = direct and is_singularity_model(self._qwen_model)
        if sing_direct:
            self._singularity_speculative = _clamp_singularity_speculative(
                _singularity_speculatives_for(self._qwen_model, self.quant_menu.get()),
                self._singularity_speculative,
            )
            sing_preset = PRESETS[SINGULARITY_PRESET_NAME]
            preset = (
                SINGULARITY_PRESET_NAME
                if (_OCR_OPTIONS[self.det_menu.get()], _OCR_OPTIONS[self.rec_menu.get()]) == (sing_preset.det, sing_preset.rec)
                else None
            )
        else:
            preset = settings.preset if settings else None
        self.preset_name.configure(text=preset or self._texts["custom"])
        index = _routing_preset_index(flow, _JA_OPTIONS[self.ja_menu.get()], self._qwen_model)
        if preset:
            index = _PRESET_NAMES.index(preset)
            self._locked_flow = preset in _LOCKED_FLOW_PRESETS
        self.slider.set(index)
        self._apply_appearance(index, preset)
        self.flow_menu.configure(state="disabled" if self._locked_flow else "normal")
        if using_vision:
            script_on = self.game_script_switch is not None and bool(self.game_script_switch.get())
            ocr = "PP-OCRv6 · Tiny det · Small rec · Vision" if script_on else "PP-OCRv6 · Tiny det · Vision"
        else:
            ocr = f"PP-OCRv6 · {self.det_menu.get().split()[-1]} det · {self.rec_menu.get().split()[-1]} rec"
        route = self._texts[FLOW_DIRECT]
        if sing_direct:
            spec_code = self._singularity_speculative
            base_trans = f"{_QWEN_MODEL_NAMES[self._qwen_model]} · {self.quant_menu.get()}"
            translator = (
                f"{base_trans} · {self._spec_label_for(spec_code)}"
                if spec_code and spec_code != SINGULARITY_SPEC_NONE
                else base_trans
            )
        elif direct:
            translator = qwen_label
        elif flow == FLOW_NLLB_VINAI:
            translator = "NLLB Custom ONNX · VinAI v2"
        else:
            translator = f"{self.ja_menu.get()} → VinAI v2"
            route = f"{self._texts[flow]} · {self._texts['english_direct']}"
        self.summary.configure(text=f"{ocr}\n{translator}\n{route}")
        self._sync_singularity_deck(direct)
        self._sync_speculative_hint(direct, using_vision)
        self._check_selection(settings)

    def _sync_speculative_hint(self, direct, using_vision):
        if direct and is_singularity_model(self._qwen_model):
            if self.speculative_hint.winfo_manager():
                self.speculative_hint.pack_forget()
            return
        mode = self._speculative_options[self.speculative_menu.get()]
        hint = ""
        if direct and mode != QWEN_SPEC_NONE:
            if self._qwen_model != "4b" or using_vision or bool(self.thinking_checkbox.get()):
                hint = self._texts["qwen_spec_4b_only"]
        if hint:
            self.speculative_hint.configure(text=hint)
            if not self.speculative_hint.winfo_manager():
                self.speculative_hint.pack(fill="x", pady=(2, 0), after=self._speculative_row)
        elif self.speculative_hint.winfo_manager():
            self.speculative_hint.pack_forget()

    def _set_save_enabled(self, enabled: bool) -> None:
        self._save_enabled = bool(enabled)
        theme = self._appearance or _STANDARD
        self.save_button.configure(
            state="normal" if self._save_enabled else "disabled",
            fg_color=theme.control if self._save_enabled else "#313244",
        )

    def _check_selection(self, settings):
        if settings is None:
            try:
                delay = int(self.delay_entry.get())
            except ValueError:
                delay = -1
            if not valid_post_translation_delay(delay):
                self._show_status(self._texts["invalid_delay"], "#f38ba8")
                self._set_save_enabled(False)
                return False
            try:
                idle_timeout = int(self.idle_timeout_entry.get())
            except ValueError:
                idle_timeout = -1
            if not valid_overlay_idle_timeout(idle_timeout):
                self._show_status(self._texts["invalid_overlay_idle_timeout"], "#f38ba8")
                self._set_save_enabled(False)
                return False
        if settings is None and self._history_value() is None:
            self._show_status(self._texts["invalid_history"], "#f38ba8")
            self._set_save_enabled(False)
            return False
        if settings is None and self._flow_options[self.flow_menu.get()] == FLOW_DIRECT:
            try:
                context = int(self.context_text.get())
            except ValueError:
                context = 0
            if not QWEN_CONTEXT_MIN <= context <= QWEN_CONTEXT_MAX:
                self._show_status(self._texts["invalid_context"], "#f9e2af")
                self._set_save_enabled(False)
                return False
            if is_singularity_model(self._qwen_model) and self._qwen_model not in QWEN_MODEL_LABELS:
                spec = singularity_model_spec(self._qwen_model)
                self._show_status(self._texts["singularity_preview"].format(model=spec.label), "#f9e2af")
                self._set_save_enabled(False)
                return False
        message, color = selection_status(
            self._root_path, settings, self._texts, original=self._original,
        )
        self._show_status(message, color)
        valid = not message
        self._set_save_enabled(valid)
        return valid

    def _save(self):
        settings = self._selection()
        self.bg_opacity_value.configure(text=f"{round(self.bg_opacity_slider.get())}%")
        self.temperature_value.configure(text=f"{normalize_qwen_temperature(self.temperature_slider.get()):.1f}")
        if not self._check_selection(settings):
            return
        if settings == self._original:
            self.destroy()
            return
        try:
            settings.save(self._root_path)
        except OSError as error:
            self._show_status(f"{self._texts['error']}\n{error}", "#f38ba8")
            return
        self.destroy()
        self._on_save(settings)
