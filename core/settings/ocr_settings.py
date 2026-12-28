"""Persist Live Trans model selections in the existing settings file."""

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from core.config import config_dir
from core.translation.qwen_assets import (
    DEFAULT_QWEN_QUANT, qwen_projector_variants, qwen_quant_options, qwen_speculative_asset,
)
from core.settings.qwen_rules import QwenRule, delete_rule_slot, save_rule_slot

OCR_SIZES = ("tiny", "small", "medium")
TEXT_HOOK_DET_SIZE = "tiny"
VISION_DET_SIZE = "tiny"
VISION_SCRIPT_REC_SIZE = "small"
DEFAULT_JA_MODEL = "mitsua"
FLOW_PIVOT = "pivot"
FLOW_DIRECT = "direct"
FLOW_NLLB_VINAI = "nllb-vinai"
_FLOWS = (FLOW_PIVOT, FLOW_DIRECT, FLOW_NLLB_VINAI)
INTERFACE_MINIMAL = "minimal"
INTERFACE_ADVANCED = "advanced"
_SETTINGS_INTERFACES = (INTERFACE_MINIMAL, INTERFACE_ADVANCED)
QWEN_2B = "2b"
QWEN_4B = "4b"
QWEN_9B = "9b"
QWEN_27B = "27b"
QWEN_4B_LIVE_V1 = "4b-live-v1"
SINGULARITY_QWEN_MODELS = (QWEN_4B_LIVE_V1,)
QWEN_MODEL_LABELS = {
    QWEN_2B: "Qwen3.5-2B Q4_K_M",
    QWEN_4B: "Qwen3.5-4B Q4_K_M",
    QWEN_9B: "Qwen3.5-9B Q4_K_M",
    QWEN_27B: "Qwen3.8-27B Q4_K_M",
    QWEN_4B_LIVE_V1: "Singularity · Live Medium Q4_K_M",
}
QWEN_CONTEXT_MIN = 1000
QWEN_CONTEXT_MAX = 25000
QWEN_CONTEXT_DEFAULT = 3000
QWEN_TEMPERATURE_MIN = 0.0
QWEN_TEMPERATURE_MAX = 1.5
QWEN_TEMPERATURE_STEP = 0.1
QWEN_TEMPERATURE_DEFAULT = 0.0
QWEN_BACKEND_AUTO = "auto"
QWEN_BACKEND_CUDA = "cuda"
QWEN_BACKEND_VULKAN = "vulkan"
QWEN_BACKENDS = (QWEN_BACKEND_AUTO, QWEN_BACKEND_CUDA, QWEN_BACKEND_VULKAN)
QWEN_SPEC_NONE = "none"
QWEN_SPEC_DFLASH = "dflash"
QWEN_SPEC_EAGLE3_V1 = "eagle3_v1"
QWEN_SPEC_EAGLE3_V2 = "eagle3_v2"
QWEN_SPEC_EAGLE3_V3 = "eagle3_v3"
QWEN_SPEC_EAGLE3_V4 = "eagle3_v4"
QWEN_SPEC_EAGLE3_V5 = "eagle3_v5"
STANDARD_QWEN_SPECULATIVE_MODES = (
    QWEN_SPEC_NONE,
    QWEN_SPEC_DFLASH,
    QWEN_SPEC_EAGLE3_V1,
    QWEN_SPEC_EAGLE3_V2,
    QWEN_SPEC_EAGLE3_V3,
)
SINGULARITY_QWEN_SPECULATIVE_MODES = (
    QWEN_SPEC_NONE,
    QWEN_SPEC_EAGLE3_V4,
    QWEN_SPEC_EAGLE3_V5,
)
QWEN_SPECULATIVE_MODES = (
    *STANDARD_QWEN_SPECULATIVE_MODES,
    QWEN_SPEC_EAGLE3_V4,
    QWEN_SPEC_EAGLE3_V5,
)
CROP_COUNTS = (1, 2, 3)
HISTORY_TURNS_MAX = 50
POST_TRANSLATION_DELAY_MAX = 5000
DEFAULT_TRANSLATION_COLOR = "#f8fafc"
DEFAULT_OVERLAY_FONT_SCALE = 100
OVERLAY_FONT_SCALE_MIN = 80
OVERLAY_FONT_SCALE_MAX = 160
DEFAULT_OVERLAY_BG_OPACITY = 75
OVERLAY_BG_OPACITY_MIN = 0
OVERLAY_BG_OPACITY_MAX = 100
DEFAULT_OVERLAY_TEXT_OUTLINE = True
DEFAULT_OVERLAY_IDLE_TIMEOUT_MS = 5000
OVERLAY_IDLE_TIMEOUT_MAX = 30000
_DEFAULT_CROP_RULE_SLOTS = ("",) * len(CROP_COUNTS)
JA_MODEL_KEYS = {
    DEFAULT_JA_MODEL: "translate-ja-en",
    "nllb": "translate-ja-en-nllb",
}


def ocr_model_key(role: str, size: str) -> str:
    return f"live-ocr-{role}" if size == "small" else f"live-ocr-{size}-{role}"


def supports_qwen_vision(variant: str) -> bool:
    return variant in qwen_projector_variants()


def supports_qwen_thinking(variant: str) -> bool:
    return variant not in SINGULARITY_QWEN_MODELS


def qwen_speculative_options(variant: str, quant: str = DEFAULT_QWEN_QUANT) -> tuple[str, ...]:
    if variant in SINGULARITY_QWEN_MODELS:
        return (
            QWEN_SPEC_NONE,
            *(
                mode for mode in (QWEN_SPEC_EAGLE3_V4, QWEN_SPEC_EAGLE3_V5)
                if qwen_speculative_asset(mode, variant, quant) is not None
            ),
        )
    return STANDARD_QWEN_SPECULATIVE_MODES


def supports_qwen_speculative(variant: str, quant: str, speculative: str) -> bool:
    return speculative in qwen_speculative_options(variant, quant)


@dataclass(frozen=True)
class OCRSettings:
    det: str = "small"
    rec: str = "small"
    ja_model: str = DEFAULT_JA_MODEL
    flow: str = FLOW_PIVOT
    qwen_context: int = QWEN_CONTEXT_DEFAULT
    qwen_rule: QwenRule | None = None
    qwen_model: str = QWEN_4B
    animation_enabled: bool = False
    settings_interface: str = INTERFACE_MINIMAL
    crop_count: int = 1
    history_turns: int = 2
    crop_rule_slots: tuple[str, ...] = _DEFAULT_CROP_RULE_SLOTS
    translation_color: str | None = None
    post_translation_delay_ms: int = 0
    qwen_quant: str = DEFAULT_QWEN_QUANT
    qwen_thinking: bool = False
    qwen_vision: bool = False
    qwen_vision_fast: bool = False
    qwen_temperature: float = QWEN_TEMPERATURE_DEFAULT
    qwen_backend: str = QWEN_BACKEND_AUTO
    qwen_speculative: str = QWEN_SPEC_NONE
    game_dictionary_enabled: bool = False
    game_script_enabled: bool = False
    overlay_font_scale: int = DEFAULT_OVERLAY_FONT_SCALE
    overlay_bg_opacity: int = DEFAULT_OVERLAY_BG_OPACITY
    overlay_text_outline: bool = DEFAULT_OVERLAY_TEXT_OUTLINE
    overlay_idle_timeout_ms: int = DEFAULT_OVERLAY_IDLE_TIMEOUT_MS
    text_hook_dual_streams: bool = False

    def __post_init__(self):
        if self.det not in OCR_SIZES or self.rec not in OCR_SIZES:
            raise ValueError(f"PP-OCRv6 model size must be one of: {', '.join(OCR_SIZES)}")
        if not isinstance(self.ja_model, str) or self.ja_model not in JA_MODEL_KEYS:
            raise ValueError("Unknown Japanese translation model.")
        if self.flow not in _FLOWS:
            raise ValueError("Unknown live translation flow.")
        if not _valid_context(self.qwen_context):
            raise ValueError("Qwen context must be an integer from 1000 to 25000 tokens.")
        if self.qwen_rule is not None and not isinstance(self.qwen_rule, QwenRule):
            raise ValueError("Invalid Qwen rule.")
        if not isinstance(self.qwen_model, str) or self.qwen_model not in QWEN_MODEL_LABELS:
            raise ValueError("Unknown Qwen translation model.")
        if not isinstance(self.animation_enabled, bool):
            raise ValueError("Animation must be enabled or disabled.")
        if type(self.game_dictionary_enabled) is not bool:
            raise ValueError("Game dictionary must be enabled or disabled.")
        if type(self.game_script_enabled) is not bool:
            raise ValueError("Game script must be enabled or disabled.")
        if self.game_dictionary_enabled and self.game_script_enabled:
            raise ValueError("Game dictionary and script cannot both be enabled.")
        if self.settings_interface not in _SETTINGS_INTERFACES:
            raise ValueError("Unknown settings interface.")
        if type(self.crop_count) is not int or self.crop_count not in CROP_COUNTS:
            raise ValueError("Choose one to three crop regions.")
        if not valid_history_turns(self.history_turns):
            raise ValueError(f"Enter a whole number from 0 to {HISTORY_TURNS_MAX} for dialogue turns.")
        if self.crop_rule_slots != _crop_values(self.crop_rule_slots, _DEFAULT_CROP_RULE_SLOTS):
            raise ValueError("Invalid crop rule slots.")
        if self.qwen_quant not in qwen_quant_options(self.qwen_model):
            raise ValueError("This quantization is unavailable for the selected Qwen model.")
        if type(self.qwen_thinking) is not bool or type(self.qwen_vision) is not bool:
            raise ValueError("Qwen Thinking and Vision must be enabled or disabled.")
        if type(self.qwen_vision_fast) is not bool:
            raise ValueError("Qwen Vision fast mode must be enabled or disabled.")
        if self.qwen_thinking and self.flow == FLOW_DIRECT and not supports_qwen_thinking(self.qwen_model):
            raise ValueError("Thinking is unavailable for the selected Qwen model.")
        if self.qwen_vision and (self.flow != FLOW_DIRECT or not supports_qwen_vision(self.qwen_model)):
            raise ValueError("Vision requires direct translation with a Qwen projector.")
        if self.qwen_vision_fast and not self.qwen_vision:
            raise ValueError("Qwen Vision fast mode requires Qwen Vision.")
        if not isinstance(self.qwen_backend, str) or self.qwen_backend not in QWEN_BACKENDS:
            raise ValueError("Unknown Qwen runtime backend.")
        speculative = normalize_qwen_speculative(self.qwen_speculative)
        if self.flow == FLOW_DIRECT and not supports_qwen_speculative(self.qwen_model, self.qwen_quant, speculative):
            raise ValueError("This speculative decoding mode is unavailable for the selected Qwen model and quantization.")
        object.__setattr__(self, "qwen_speculative", speculative)
        object.__setattr__(self, "qwen_temperature", normalize_qwen_temperature(self.qwen_temperature))
        if not valid_post_translation_delay(self.post_translation_delay_ms):
            raise ValueError("Post-translation delay must be an integer from 0 to 5000 ms.")
        if self.translation_color is not None and not _valid_translation_color(self.translation_color):
            raise ValueError("Translation color must use #RRGGBB.")
        if not valid_overlay_font_scale(self.overlay_font_scale):
            raise ValueError(
                f"Overlay font scale must be an integer from {OVERLAY_FONT_SCALE_MIN} to {OVERLAY_FONT_SCALE_MAX}."
            )
        if not valid_overlay_bg_opacity(self.overlay_bg_opacity):
            raise ValueError(
                f"Overlay background opacity must be an integer from {OVERLAY_BG_OPACITY_MIN} to {OVERLAY_BG_OPACITY_MAX}."
            )
        if type(self.overlay_text_outline) is not bool:
            raise ValueError("Overlay text outline must be enabled or disabled.")
        if not valid_overlay_idle_timeout(self.overlay_idle_timeout_ms):
            raise ValueError(f"Overlay idle timeout must be an integer from 0 to {OVERLAY_IDLE_TIMEOUT_MAX} ms.")
        if type(self.text_hook_dual_streams) is not bool:
            raise ValueError("Dual Text Hook streams must be enabled or disabled.")

    def without_qwen_rule(self, slot_id: str) -> "OCRSettings":
        rule = self.qwen_rule
        if rule is not None and rule.id == slot_id:
            rule = None
        return replace(self, qwen_rule=rule,
                       crop_rule_slots=tuple("" if slot == slot_id else slot for slot in self.crop_rule_slots))

    def with_synced_qwen_rule(self, rule: QwenRule) -> "OCRSettings":
        if self.qwen_rule is not None and self.qwen_rule.id == rule.id and self.qwen_rule != rule:
            return replace(self, qwen_rule=rule)
        return self

    def same_pipeline_as(self, other: "OCRSettings") -> bool:
        return replace(
            self, animation_enabled=other.animation_enabled, settings_interface=other.settings_interface,
            translation_color=other.translation_color, post_translation_delay_ms=other.post_translation_delay_ms,
            crop_count=other.crop_count, history_turns=other.history_turns, qwen_context=other.qwen_context,
            qwen_temperature=other.qwen_temperature,
            game_dictionary_enabled=other.game_dictionary_enabled,
            game_script_enabled=other.game_script_enabled,
            overlay_font_scale=other.overlay_font_scale, overlay_bg_opacity=other.overlay_bg_opacity,
            overlay_text_outline=other.overlay_text_outline, overlay_idle_timeout_ms=other.overlay_idle_timeout_ms,
            text_hook_dual_streams=other.text_hook_dual_streams,
        ) == other

    @property
    def uses_game_dictionary(self) -> bool:
        return self.game_dictionary_enabled and self.flow == FLOW_DIRECT and not self.qwen_vision

    @property
    def uses_game_script(self) -> bool:
        return self.game_script_enabled

    @property
    def preset(self) -> str | None:
        model = self.qwen_model if self.flow == FLOW_DIRECT else self.ja_model
        for name, preset in PRESETS.items():
            if (self.det, self.rec, self.flow) != (preset.det, preset.rec, preset.flow):
                continue
            preset_model = preset.qwen_model if preset.flow == FLOW_DIRECT else preset.ja_model
            if self.flow == FLOW_NLLB_VINAI or model == preset_model:
                return name
        return None

    @staticmethod
    def _path(root: Path) -> Path:
        return config_dir(root) / "settings.json"

    @staticmethod
    def _legacy_path(root: Path) -> Path:
        return root / "models" / "live-ocr" / "settings.json"

    @classmethod
    def load(cls, root: Path) -> "OCRSettings":
        path = cls._path(root)
        if not path.is_file():
            legacy = cls._legacy_path(root)
            if legacy.is_file():
                path = legacy
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(values, dict):
                det = values.get("det")
                if not isinstance(det, str) or det not in OCR_SIZES:
                    det = "small"
                rec = values.get("rec")
                if not isinstance(rec, str) or rec not in OCR_SIZES:
                    rec = "small"
                ja_model = values.get("ja_model")
                if not isinstance(ja_model, str) or ja_model not in JA_MODEL_KEYS:
                    ja_model = DEFAULT_JA_MODEL
                flow = values.get("flow")
                if not isinstance(flow, str) or flow not in _FLOWS:
                    flow = FLOW_PIVOT
                context = values.get("qwen_context")
                if not _valid_context(context):
                    context = QWEN_CONTEXT_DEFAULT
                rule = QwenRule.from_json(values.get("qwen_rule"))
                qwen_model = values.get("qwen_model")
                if not isinstance(qwen_model, str) or qwen_model not in QWEN_MODEL_LABELS:
                    qwen_model = QWEN_4B
                interface = values.get("settings_interface")
                crop_count = values.get("crop_count")
                history_turns = values.get("history_turns")
                color = values.get("translation_color")
                delay = values.get("post_translation_delay_ms")
                quant = values.get("qwen_quant")
                if not isinstance(quant, str) or quant not in qwen_quant_options(qwen_model):
                    quant = DEFAULT_QWEN_QUANT
                font_scale = values.get("overlay_font_scale")
                bg_opacity = values.get("overlay_bg_opacity")
                text_outline = values.get("overlay_text_outline")
                idle_timeout = values.get("overlay_idle_timeout_ms")
                raw_temperature = values.get("qwen_temperature")
                qwen_temperature = (
                    normalize_qwen_temperature(raw_temperature)
                    if valid_qwen_temperature(raw_temperature)
                    else QWEN_TEMPERATURE_DEFAULT
                )
                qwen_thinking = (
                    values.get("qwen_thinking") is True
                    and (flow != FLOW_DIRECT or supports_qwen_thinking(qwen_model))
                )
                qwen_vision = (
                    values.get("qwen_vision") is True and flow == FLOW_DIRECT and supports_qwen_vision(qwen_model)
                )
                qwen_vision_fast = values.get("qwen_vision_fast") is True and qwen_vision
                raw_backend = values.get("qwen_backend")
                qwen_backend = (
                    raw_backend if isinstance(raw_backend, str) and raw_backend in QWEN_BACKENDS
                    else QWEN_BACKEND_AUTO
                )
                raw_speculative = values.get("qwen_speculative")
                try:
                    qwen_speculative = normalize_qwen_speculative(raw_speculative)
                except ValueError:
                    qwen_speculative = QWEN_SPEC_NONE
                if flow == FLOW_DIRECT and not supports_qwen_speculative(qwen_model, quant, qwen_speculative):
                    qwen_speculative = QWEN_SPEC_NONE
                game_script_enabled = values.get("game_script_enabled") is True
                game_dictionary_enabled = (
                    values.get("game_dictionary_enabled") is True
                    and not game_script_enabled
                    and not qwen_vision
                )
                return cls(
                    det, rec,
                    ja_model, flow, context, rule, qwen_model,
                    animation_enabled=values.get("animation_enabled") is True,
                    settings_interface=(
                        interface if isinstance(interface, str) and interface in _SETTINGS_INTERFACES
                        else INTERFACE_MINIMAL
                    ),
                    crop_count=crop_count if type(crop_count) is int and crop_count in CROP_COUNTS else 1,
                    history_turns=history_turns if valid_history_turns(history_turns) else 2,
                    crop_rule_slots=_crop_values(values.get("crop_rule_slots"), _DEFAULT_CROP_RULE_SLOTS),
                    translation_color=color if _valid_translation_color(color) else None,
                    post_translation_delay_ms=delay if valid_post_translation_delay(delay) else 0,
                    qwen_quant=quant,
                    qwen_thinking=qwen_thinking,
                    qwen_vision=qwen_vision,
                    qwen_vision_fast=qwen_vision_fast,
                    qwen_temperature=qwen_temperature,
                    qwen_backend=qwen_backend,
                    qwen_speculative=qwen_speculative,
                    game_dictionary_enabled=game_dictionary_enabled,
                    game_script_enabled=game_script_enabled,
                    overlay_font_scale=(
                        font_scale if valid_overlay_font_scale(font_scale) else DEFAULT_OVERLAY_FONT_SCALE
                    ),
                    overlay_bg_opacity=(
                        bg_opacity if valid_overlay_bg_opacity(bg_opacity) else DEFAULT_OVERLAY_BG_OPACITY
                    ),
                    overlay_text_outline=(
                        text_outline if type(text_outline) is bool else DEFAULT_OVERLAY_TEXT_OUTLINE
                    ),
                    overlay_idle_timeout_ms=(
                        idle_timeout if valid_overlay_idle_timeout(idle_timeout) else DEFAULT_OVERLAY_IDLE_TIMEOUT_MS
                    ),
                    text_hook_dual_streams=values.get("text_hook_dual_streams") is True,
                )
        except (OSError, ValueError, TypeError):
            pass
        return cls()

    def save(self, root: Path) -> None:
        path = self._path(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(asdict(self), stream)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def sync_saved_qwen_rule(root: Path, rule: QwenRule) -> OCRSettings:
    previous = OCRSettings.load(root)
    updated = previous.with_synced_qwen_rule(rule)
    if updated != previous:
        updated.save(root)
    return updated


def save_saved_qwen_rule(
    root: Path, *, name: str, text: str, slot_id: str | None = None,
) -> QwenRule:
    if slot_id is None:
        return save_rule_slot(root, name=name, text=text, slot_id=None)
    previous = OCRSettings.load(root)
    if previous.qwen_rule is None or previous.qwen_rule.id != slot_id:
        return save_rule_slot(root, name=name, text=text, slot_id=slot_id)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Enter a name for the rule slot.")
    candidate = QwenRule(slot_id, name.strip(), text)
    updated = previous.with_synced_qwen_rule(candidate)
    if updated != previous:
        updated.save(root)
    try:
        return save_rule_slot(root, name=name, text=text, slot_id=slot_id)
    except (OSError, ValueError):
        if updated != previous:
            previous.save(root)
        raise


def delete_saved_qwen_rule(root: Path, slot_id: str) -> None:
    previous = OCRSettings.load(root)
    updated = previous.without_qwen_rule(slot_id)
    if updated != previous:
        updated.save(root)
    try:
        delete_rule_slot(root, slot_id)
    except (OSError, ValueError):
        if updated != previous:
            previous.save(root)
        raise


def _valid_context(context) -> bool:
    return type(context) is int and QWEN_CONTEXT_MIN <= context <= QWEN_CONTEXT_MAX


def valid_qwen_temperature(value) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and QWEN_TEMPERATURE_MIN <= value <= QWEN_TEMPERATURE_MAX
    )


def normalize_qwen_temperature(value) -> float:
    if not valid_qwen_temperature(value):
        raise ValueError("Qwen temperature must be a number from 0.0 to 1.5.")
    rounded = round(float(value), 1)
    return 0.0 if rounded == 0 else rounded


def normalize_qwen_speculative(value) -> str:
    if value is False or value is None:
        return QWEN_SPEC_NONE
    if value is True:
        return QWEN_SPEC_EAGLE3_V3
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("", "off", QWEN_SPEC_NONE):
            return QWEN_SPEC_NONE
        if cleaned in QWEN_SPECULATIVE_MODES:
            return cleaned
    raise ValueError("Unknown Qwen speculative decoding mode.")


def valid_post_translation_delay(value) -> bool:
    return type(value) is int and 0 <= value <= POST_TRANSLATION_DELAY_MAX


def valid_history_turns(value) -> bool:
    return type(value) is int and 0 <= value <= HISTORY_TURNS_MAX


def valid_overlay_font_scale(value) -> bool:
    return type(value) is int and OVERLAY_FONT_SCALE_MIN <= value <= OVERLAY_FONT_SCALE_MAX


def valid_overlay_bg_opacity(value) -> bool:
    return type(value) is int and OVERLAY_BG_OPACITY_MIN <= value <= OVERLAY_BG_OPACITY_MAX


def valid_overlay_idle_timeout(value) -> bool:
    return type(value) is int and 0 <= value <= OVERLAY_IDLE_TIMEOUT_MAX


def _valid_translation_color(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value) is not None


def _crop_values(values, defaults):
    if not isinstance(values, (list, tuple)) or len(values) != len(defaults):
        return defaults
    return tuple(
        value if isinstance(value, str) else default
        for value, default in zip(values, defaults, strict=True)
    )


PRESETS = {
    "Flash": OCRSettings(),
    "Medium": OCRSettings(det="medium", rec="small", flow=FLOW_NLLB_VINAI),
    "High": OCRSettings("medium", "medium", flow=FLOW_DIRECT, qwen_model=QWEN_2B),
    "Ultra": OCRSettings("medium", "medium", flow=FLOW_DIRECT, qwen_quant="UD-Q5_K_XL"),
    "Extreme": OCRSettings("medium", "medium", flow=FLOW_DIRECT, qwen_model=QWEN_9B),
    "Ultimate": OCRSettings("medium", "medium", flow=FLOW_DIRECT, qwen_model=QWEN_27B),
    "Singularity": OCRSettings(
        "medium", "medium", flow=FLOW_DIRECT,
        qwen_model=QWEN_4B_LIVE_V1, qwen_quant=DEFAULT_QWEN_QUANT,
        qwen_speculative=QWEN_SPEC_EAGLE3_V5,
    ),
}
