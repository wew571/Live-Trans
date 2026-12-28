"""Handle settings requests from the local WebView on the dashboard thread."""

from dataclasses import replace

from pywintypes import error as Win32Error

from core.app_update import display_version
from core.settings.ocr_settings import (
    DEFAULT_QWEN_QUANT,
    DEFAULT_TRANSLATION_COLOR,
    FLOW_DIRECT,
    HISTORY_TURNS_MAX,
    OVERLAY_BG_OPACITY_MAX,
    OVERLAY_BG_OPACITY_MIN,
    OVERLAY_FONT_SCALE_MAX,
    OVERLAY_FONT_SCALE_MIN,
    OVERLAY_IDLE_TIMEOUT_MAX,
    POST_TRANSLATION_DELAY_MAX,
    valid_overlay_idle_timeout,
    valid_post_translation_delay,
    PRESETS,
    QWEN_CONTEXT_MAX,
    QWEN_CONTEXT_MIN,
    QWEN_TEMPERATURE_MAX,
    QWEN_TEMPERATURE_MIN,
    QWEN_TEMPERATURE_STEP,
    normalize_qwen_temperature,
    supports_qwen_vision,
    valid_history_turns,
)
from core.setup.setup_models import (
    qwen_dflash_path, qwen_eagle3_v1_path, qwen_eagle3_v2_path, qwen_eagle3_v3_path, qwen_quant_options,
)
from frontend.live.game_dictionary_window import SCRIPT_LABELS, SPEAKER_BOX_LABELS
from frontend.settings.ocr_settings_window import (
    PREVIEW_QWEN_LIVE_V1,
    PREVIEW_QWEN_LIVE_V1_QUANTS,
    SINGULARITY_PRESET_NAME,
    SINGULARITY_SPEC_EAGLE3_V4,
    SINGULARITY_SPEC_EAGLE3_V5,
    _LABELS,
    _PRESET_APPEARANCES,
    _QWEN_MODEL_NAMES,
    _SINGULARITY_PRESET_FIELDS,
    _call_with_appearance,
    _qwen_quants_for,
    is_singularity_model,
    selection_status,
    singularity_model_spec,
    singularity_models_payload,
)
from frontend.settings.qwen_rules_window import QwenRulesWindow
from frontend.windows_shell import place_window_beside, raise_settings_window


def _preset_fields(settings):
    return {
        "det": settings.det, "rec": settings.rec, "ja_model": settings.ja_model,
        "flow": settings.flow, "qwen_model": settings.qwen_model, "qwen_quant": settings.qwen_quant,
    }


class WebSettingsSession:
    _on_rules_changed = None
    _on_auxiliary_window = None

    def __init__(self, parent, root, settings, language, on_save, *,
                 on_update=None, on_dictionary=None, on_speaker_boxes=None, on_script=None,
                 on_rules_changed=None, on_auxiliary_window=None):
        self._parent = parent
        self._root = root
        self._original = settings
        self._language = language
        self._texts = _LABELS[language]
        self._on_save = on_save
        self._on_update = on_update
        self._on_dictionary = on_dictionary
        self._on_speaker_boxes = on_speaker_boxes
        self._on_script = on_script
        self._on_rules_changed = on_rules_changed
        self._on_auxiliary_window = on_auxiliary_window
        self._selected_rule = settings.qwen_rule
        self._rules_window = None
        self._game_editor = None

    def request(self, method, draft, reply):
        if method == "bootstrap":
            reply(self._bootstrap())
        elif method == "manage_rules":
            self._manage_rules(draft, reply)
        elif method == "manage_dictionary":
            self._manage_game_editor(self._on_dictionary, draft, reply)
        elif method == "manage_speaker_boxes":
            self._manage_game_editor(self._on_speaker_boxes, draft, reply)
        elif method == "manage_script":
            self._manage_game_editor(self._on_script, draft, reply)
        elif method == "updates" and self._on_update is not None:
            reply(self._on_update(draft))
        elif method in {"validate", "save"}:
            reply(self._check(draft, save=(method == "save")))

    def close(self):
        if self._rules_window is not None:
            self._rules_window.destroy()
        if self._game_editor is not None:
            self._game_editor.destroy()

    def _rule_name(self):
        return self._selected_rule.name if self._selected_rule else None

    def _bootstrap(self):
        return {
            "language": self._language,
            "app_version": display_version(self._root),
            "updates": self._on_update("status") if self._on_update is not None else None,
            "game_dictionary": self._on_dictionary is not None,
            "speaker_boxes": self._on_speaker_boxes is not None,
            "speaker_boxes_label": SPEAKER_BOX_LABELS[self._language]["title"],
            "game_script": self._on_script is not None,
            "game_script_labels": {
                "enabled": SCRIPT_LABELS[self._language]["enabled"],
                "title": SCRIPT_LABELS[self._language]["title"],
            },
            "settings": {
                **_preset_fields(self._original),
                "qwen_context": self._original.qwen_context,
                "qwen_quant": self._original.qwen_quant,
                "qwen_thinking": self._original.qwen_thinking,
                "qwen_vision": self._original.qwen_vision,
                "qwen_vision_fast": self._original.qwen_vision_fast,
                "qwen_temperature": self._original.qwen_temperature,
                "qwen_backend": self._original.qwen_backend,
                "qwen_speculative": self._original.qwen_speculative,
                "animation_enabled": self._original.animation_enabled,
                "settings_interface": self._original.settings_interface,
                "crop_count": self._original.crop_count,
                "history_turns": self._original.history_turns,
                "game_dictionary_enabled": self._original.game_dictionary_enabled,
                "game_script_enabled": self._original.game_script_enabled,
                "post_translation_delay_ms": self._original.post_translation_delay_ms,
                "translation_color": self._original.translation_color,
                "overlay_font_scale": self._original.overlay_font_scale,
                "overlay_bg_opacity": self._original.overlay_bg_opacity,
                "overlay_text_outline": self._original.overlay_text_outline,
                "overlay_idle_timeout_ms": self._original.overlay_idle_timeout_ms,
                "text_hook_dual_streams": self._original.text_hook_dual_streams,
                "rule_name": self._rule_name(),
            },
            "presets": [
                *[{"name": name, **_preset_fields(preset)} for name, preset in PRESETS.items()],
                {"name": SINGULARITY_PRESET_NAME, **_SINGULARITY_PRESET_FIELDS},
            ],
            "singularity_models": singularity_models_payload(),
            "singularity_labels": {"model": self._texts["singularity_model"]},
            "qwen_models": _QWEN_MODEL_NAMES,
            "qwen_default_quant": DEFAULT_QWEN_QUANT,
            "qwen_quants": {variant: list(_qwen_quants_for(variant)) for variant in _QWEN_MODEL_NAMES},
            "qwen_vision_models": [variant for variant in _QWEN_MODEL_NAMES if supports_qwen_vision(variant)],
            "qwen_option_labels": {
                key: self._texts[f"qwen_{key}"]
                for key in (
                    "quant", "temperature", "temperature_hint", "thinking", "vision", "vision_hint",
                    "backend", "backend_auto", "backend_cuda", "backend_vulkan",
                    "speculative", "spec_none", "spec_dflash", "spec_eagle3_v1", "spec_eagle3_v2", "spec_eagle3_v3",
                    "spec_eagle3_v4", "spec_eagle3_v5",
                    "spec_missing", "spec_4b_only", "vision_fast",
                )
            },
            "qwen_speculative_ready": {
                "dflash": (p := qwen_dflash_path(self._root, "4b")) is not None and p.is_file(),
                "eagle3_v1": (p := qwen_eagle3_v1_path(self._root, "4b")) is not None and p.is_file(),
                "eagle3_v2": (p := qwen_eagle3_v2_path(self._root, "4b")) is not None and p.is_file(),
                "eagle3_v3": (p := qwen_eagle3_v3_path(self._root, "4b")) is not None and p.is_file(),
            },
            "crop_labels": {
                "count": self._texts["crop_count"], "history": self._texts["history_turns"],
            },
            "history_turns_max": HISTORY_TURNS_MAX,
            "delay_max": POST_TRANSLATION_DELAY_MAX,
            "delay_label": self._texts["post_translation_delay"],
            "delay_hint": self._texts["delay_hint"],
            "translation_color_labels": {
                "label": self._texts["translation_color"], "default": self._texts["default_color"],
            },
            "overlay_appearance_labels": {
                "font_scale": self._texts["overlay_font_scale"],
                "bg_opacity": self._texts["overlay_bg_opacity"],
                "text_outline": self._texts["overlay_text_outline"],
                "idle_timeout": self._texts["overlay_idle_timeout"],
                "idle_timeout_hint": self._texts["overlay_idle_timeout_hint"],
            },
            "text_hook_dual_streams_label": self._texts["text_hook_dual_streams"],
            "overlay_font_scale_min": OVERLAY_FONT_SCALE_MIN,
            "overlay_font_scale_max": OVERLAY_FONT_SCALE_MAX,
            "overlay_bg_opacity_min": OVERLAY_BG_OPACITY_MIN,
            "overlay_bg_opacity_max": OVERLAY_BG_OPACITY_MAX,
            "overlay_idle_timeout_max": OVERLAY_IDLE_TIMEOUT_MAX,
            "default_translation_color": DEFAULT_TRANSLATION_COLOR,
            "context_min": QWEN_CONTEXT_MIN,
            "context_max": QWEN_CONTEXT_MAX,
            "qwen_temperature_min": QWEN_TEMPERATURE_MIN,
            "qwen_temperature_max": QWEN_TEMPERATURE_MAX,
            "qwen_temperature_step": QWEN_TEMPERATURE_STEP,
        }

    def _check(self, draft, *, save):
        try:
            flow = draft["flow"]
            raw_delay = draft.get("post_translation_delay_ms", self._original.post_translation_delay_ms)
            try:
                delay = int(raw_delay) if type(raw_delay) in (int, str) else -1
            except ValueError:
                delay = -1
            if not valid_post_translation_delay(delay):
                return {"ok": False, "message": self._texts["invalid_delay"], "preset": None}
            raw_idle_timeout = draft.get("overlay_idle_timeout_ms", self._original.overlay_idle_timeout_ms)
            try:
                idle_timeout = int(raw_idle_timeout) if type(raw_idle_timeout) in (int, str) else -1
            except ValueError:
                idle_timeout = -1
            if not valid_overlay_idle_timeout(idle_timeout):
                return {"ok": False, "message": self._texts["invalid_overlay_idle_timeout"], "preset": None}
            history = draft.get("history_turns", self._original.history_turns)
            if not valid_history_turns(history):
                if flow == FLOW_DIRECT:
                    return {"ok": False, "message": self._texts["invalid_history"], "preset": None}
                history = self._original.history_turns
            raw_context = draft["qwen_context"]
            try:
                context = int(raw_context) if type(raw_context) in (int, str) else 0
            except ValueError:
                context = 0
            if not QWEN_CONTEXT_MIN <= context <= QWEN_CONTEXT_MAX:
                if flow == FLOW_DIRECT:
                    return {"ok": False, "message": self._texts["invalid_context"], "preset": None}
                context = self._original.qwen_context
            variant = draft["qwen_model"]
            sing_spec = singularity_model_spec(variant)
            if sing_spec is not None:
                if flow == FLOW_DIRECT:
                    quant = draft.get("qwen_quant", sing_spec.default_quant)
                    speculative = draft.get("qwen_speculative", sing_spec.default_speculative)
                    if (
                        draft.get("det") not in ("tiny", "small", "medium")
                        or draft.get("rec") not in ("tiny", "small", "medium")
                        or quant not in sing_spec.quants
                        or speculative not in sing_spec.speculatives
                    ):
                        return {"ok": False, "message": self._texts["error"], "preset": None}
                    preset = (
                        SINGULARITY_PRESET_NAME
                        if (draft["det"], draft["rec"]) == ("medium", "medium")
                        else None
                    )
                    return {
                        "ok": False,
                        "message": self._texts["singularity_preview"].format(model=sing_spec.label),
                        "preset": preset,
                        "color": "#f9e2af",
                    }
                variant = self._original.qwen_model
            quants = qwen_quant_options(variant)
            default_quant = self._original.qwen_quant if self._original.qwen_quant in quants else DEFAULT_QWEN_QUANT
            raw_quant = draft.get("qwen_quant", default_quant)
            quant = default_quant if sing_spec is not None else raw_quant
            thinking = draft.get("qwen_thinking", self._original.qwen_thinking)
            vision_supported = flow == FLOW_DIRECT and supports_qwen_vision(variant)
            vision = draft.get("qwen_vision", vision_supported and self._original.qwen_vision)
            raw_vision_fast = draft.get("qwen_vision_fast", self._original.qwen_vision_fast if vision else False)
            if type(raw_vision_fast) is not bool:
                raise ValueError("Invalid vision fast flag")
            backend = draft.get("qwen_backend", self._original.qwen_backend)
            raw_speculative = draft.get("qwen_speculative", self._original.qwen_speculative)
            speculative = (
                self._original.qwen_speculative
                if sing_spec is not None and raw_speculative in (SINGULARITY_SPEC_EAGLE3_V4, SINGULARITY_SPEC_EAGLE3_V5)
                else raw_speculative
            )
            temperature = normalize_qwen_temperature(
                draft.get("qwen_temperature", self._original.qwen_temperature),
            )
            game_script_enabled = draft.get("game_script_enabled", self._original.game_script_enabled)
            vision_fast = bool(vision is True and raw_vision_fast and not game_script_enabled)
            if vision is True:
                game_dictionary_enabled = False
            elif "game_dictionary_enabled" in draft:
                game_dictionary_enabled = draft["game_dictionary_enabled"]
            elif game_script_enabled is True:
                game_dictionary_enabled = False
            else:
                game_dictionary_enabled = self._original.game_dictionary_enabled
            if "game_script_enabled" not in draft and game_dictionary_enabled is True:
                game_script_enabled = False
            settings = replace(
                self._original, det=draft["det"], rec=draft["rec"], ja_model=draft["ja_model"],
                flow=flow, qwen_context=context, qwen_rule=self._selected_rule, qwen_model=variant,
                qwen_quant=quant, qwen_thinking=thinking, qwen_vision=vision,
                qwen_vision_fast=vision_fast,
                qwen_temperature=temperature,
                qwen_backend=backend,
                qwen_speculative=speculative,
                animation_enabled=draft.get("animation_enabled", self._original.animation_enabled),
                settings_interface=draft.get("settings_interface", self._original.settings_interface),
                crop_count=draft.get("crop_count", self._original.crop_count),
                game_dictionary_enabled=game_dictionary_enabled,
                game_script_enabled=game_script_enabled,
                history_turns=history,
                post_translation_delay_ms=delay,
                translation_color=draft.get("translation_color", self._original.translation_color),
                overlay_font_scale=draft.get("overlay_font_scale", self._original.overlay_font_scale),
                overlay_bg_opacity=draft.get("overlay_bg_opacity", self._original.overlay_bg_opacity),
                overlay_text_outline=draft.get("overlay_text_outline", self._original.overlay_text_outline),
                overlay_idle_timeout_ms=idle_timeout,
                text_hook_dual_streams=draft.get("text_hook_dual_streams", self._original.text_hook_dual_streams),
            )
        except (KeyError, TypeError, ValueError):
            return {"ok": False, "message": self._texts["error"], "preset": None}

        message, color = selection_status(self._root, settings, self._texts, original=self._original)
        if not message and save and settings != self._original:
            try:
                settings.save(self._root)
            except OSError as error:
                message = f"{self._texts['error']}\n{error}"
                color = "#f38ba8"
            else:
                self._original = settings
                self._on_save(settings)
        result = {"ok": not message, "message": message, "preset": settings.preset}
        if message:
            result["color"] = color
        return result

    def _manage_rules(self, draft, reply):
        if self._rules_window is not None:
            self._rules_window.focus_set()
            reply({"rule_name": self._rule_name()})
            return

        options = draft if isinstance(draft, dict) else {}
        settings_hwnd = options.get("settings_hwnd")
        preset = options.get("theme_preset")
        appearance = _PRESET_APPEARANCES.get(preset) if isinstance(preset, str) else None
        if type(settings_hwnd) is not int or settings_hwnd <= 0:
            settings_hwnd = None
        window = QwenRulesWindow(
            self._parent, self._root, self._language, self._selected_rule, self._select_rule,
            on_delete=self._rule_deleted, on_update=self._rule_updated,
            restore_parent_grab=False, appearance=appearance,
        )
        if self._on_auxiliary_window is not None and self._on_auxiliary_window(window) is False:
            reply({"rule_name": self._rule_name()})
            return
        self._rules_window = window

        def closed(event):
            if event.widget is window:
                self._rules_window = None
                if settings_hwnd:
                    try:
                        raise_settings_window(settings_hwnd)
                    except (Win32Error, OverflowError):
                        pass
                reply({"rule_name": self._rule_name()})

        window.bind("<Destroy>", closed, add="+")
        window.attributes("-topmost", True)
        window.lift()
        window.focus_force()
        if settings_hwnd:
            try:
                place_window_beside(window, settings_hwnd)
            except (Win32Error, OverflowError):
                # Settings can close while Tk is creating the rules dialog.
                pass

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
        updated = self._original.with_synced_qwen_rule(rule)
        if updated != self._original:
            self._original = updated
            self._on_save(updated)
        if self._on_rules_changed is not None:
            self._on_rules_changed()

    def _select_rule(self, rule):
        self._selected_rule = rule

    def _manage_game_editor(self, open_editor, draft, reply):
        if open_editor is None or self._game_editor is not None:
            reply({})
            return
        options = draft if isinstance(draft, dict) else {}
        preset = options.get("theme_preset")
        appearance = _PRESET_APPEARANCES.get(preset) if isinstance(preset, str) else None
        window = _call_with_appearance(open_editor, appearance=appearance)
        if window is None:
            reply({})
            return
        self._game_editor = window
        settings_hwnd = options.get("settings_hwnd")
        if type(settings_hwnd) is not int or settings_hwnd <= 0:
            settings_hwnd = None

        def closed(event):
            if event.widget is window:
                self._game_editor = None
                if settings_hwnd:
                    try:
                        raise_settings_window(settings_hwnd)
                    except (Win32Error, OverflowError):
                        pass
                reply({})

        window.bind("<Destroy>", closed, add="+")
        if settings_hwnd:
            try:
                place_window_beside(window, settings_hwnd)
            except (Win32Error, OverflowError):
                pass
