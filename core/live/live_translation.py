"""Capture desktop frames and translate the newest frame on a separate thread."""

from __future__ import annotations

import inspect
import logging
from collections import OrderedDict, deque
from concurrent.futures import Future, wait
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from math import isfinite
from threading import Condition, Thread
from time import perf_counter, sleep
from typing import Callable, Protocol

import numpy as np
from numpy.typing import NDArray

from core.capture_pixels import capture_bgr
from core.game.live_game_dictionary import GameDictionary, normalize_name
from core.game.live_game_script import GameScript
from core.settings.ocr_settings import normalize_qwen_temperature
from core.translation.live_models import (
    LiveRequestCancelled,
    LiveWorkerDisconnected,
    RecoverableLiveModelError,
    cancel_inflight_request,
    capture_inflight_request,
)
from core.translation.quality import assess_translation, contextual_cache_key
from core.live import live_perf
from core.ocr.live_ocr_gate import CropOcrGate, TextStrokeSignature
from core.live.live_text_processing import (
    canonical_live_key,
    is_ocr_noise_variant,
    normalize_live_text,
    read_cached_translation,
    remember_translation,
    strip_lone_surrogates,
)


Region = tuple[int, int, int, int]  # x, y, width, height in screen pixels
Box = tuple[int, int, int, int]  # left, top, right, bottom, relative to region
Frame = NDArray[np.uint8]
_DIALOGUE_EXTENSION_SECONDS = 3
_STROKE_CHECK_INTERVAL = 0.04
# A short CT2 translation can finish before the next full-screen OCR pass.
_PREVIEW_CONFIRM_SECONDS = 0.20
_SPEAKER_CACHE_SIZE = 128
_CONTEXTUAL_CACHE_SIZE = 256
_AMBIGUOUS_SPEAKERS = frozenset({
    "???", "？？？", "?", "？", "不明", "誰か", "少女", "少年", "男", "女", "声",
})
_LOG = logging.getLogger(__name__)


def _cacheable_speaker(name_key: str) -> bool:
    """Return True when a normalized speaker key is concrete enough to cache across turns."""
    normalized = normalize_name(name_key) if name_key else ""
    return bool(normalized) and normalized not in _AMBIGUOUS_SPEAKERS and not set(normalized) <= {"?"}


@dataclass(frozen=True)
class WindowCrop:
    left: float
    top: float
    right: float
    bottom: float
    speaker_box: WindowCrop | None = None  # Relative to this crop.

    @classmethod
    def from_selection(cls, selection: Region, window: Region):
        x, y, width, height = selection
        window_x, window_y, window_width, window_height = window
        return cls(
            (x - window_x) / window_width,
            (y - window_y) / window_height,
            (x + width - window_x) / window_width,
            (y + height - window_y) / window_height,
        )

    def box(self, width: int, height: int) -> Box:
        left = min(width - 1, round(self.left * width))
        top = min(height - 1, round(self.top * height))
        return left, top, max(left + 1, round(self.right * width)), max(top + 1, round(self.bottom * height))


class _Models(Protocol):
    qwen_startup_pending: bool

    def prepare(self) -> None: ...

    def ocr(self, frame: Frame) -> list[tuple[Box, str]]: ...

    def prefetch_ocr(self, frame: Frame) -> Future | None: ...

    def finish_ocr(self, future: Future, frame: Frame) -> list[tuple[Box, str]]: ...

    def translate(self, texts: list[str]) -> list[str]: ...

    def translate_contextual(self, text: str, *, role: str, rules: str, speaker: str, history,
                             glossary: tuple[tuple[str, str], ...] = ()) -> str: ...

    def translate_image(self, frame: Frame, *, role: str, rules: str, speaker: str, history) -> tuple[str, str]: ...

    def detect_text(self, frame: Frame) -> list[tuple[Box, float]]: ...

    def close(self) -> None: ...


class _Capture(Protocol):
    def grab(self, region: Region) -> Frame | None:
        """Return a stable BGR frame, or None if no new frame is ready."""
        ...


@dataclass(frozen=True)
class TranslatedLine:
    box: Box
    source: str
    translation: str
    compact_background: bool = False
    cover_source: bool = False
    role: str = "dialogue"
    box_policy: str = "cover_box"
    _confirmed_name: bool = field(default=False, repr=False, compare=False)
    _glossary: tuple[tuple[str, str], ...] = field(default=(), repr=False, compare=False)
    _speaker: str | None = field(default=None, repr=False, compare=False)
    _rules: str | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class LiveUpdate:
    region: Region
    lines: tuple[TranslatedLine, ...]
    error: str | None = None
    token_count: int | None = None
    request_id: int | None = None
    render_id: int | None = None
    is_partial: bool = False
    tokens_per_second: float | None = None
    latency_ms: float | None = None


class _MssCapture:
    def __init__(self, desktop):
        self._desktop = desktop

    def grab(self, region: Region) -> Frame:
        left, top, width, height = region
        pixels = self._desktop.grab(dict(left=left, top=top, width=width, height=height))
        return capture_bgr(np.asarray(pixels))


@contextmanager
def _open_desktop():
    from mss import mss

    with mss() as desktop:
        yield _MssCapture(desktop)


def _supported_kwargs(func, **candidates):
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return {}
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return candidates
    return {
        name: value
        for name, value in candidates.items()
        if (param := parameters.get(name)) is not None
        and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def _join_line_fragments_with_members(
    detected: list[tuple[Box, str]],
) -> list[tuple[Box, str, list[tuple[Box, str]]]]:
    """Rejoin one text line split at a dash, ellipsis, or wide space while keeping raw items."""
    rows: list[tuple[Box, str, list[tuple[Box, str]]]] = []
    for box, text in sorted(detected, key=lambda item: (item[0][0], item[0][1])):
        left, top, right, bottom = box
        height = bottom - top
        center_y = (top + bottom) / 2
        best_index = None
        best_score = None
        for index, ((row_left, row_top, row_right, row_bottom), _, _) in enumerate(rows):
            row_height = row_bottom - row_top
            smaller = min(height, row_height)
            vert_overlap = min(bottom, row_bottom) - max(top, row_top)
            horiz_overlap = min(right, row_right) - max(left, row_left)
            smaller_width = min(right - left, row_right - row_left)
            if (
                vert_overlap >= 0.5 * smaller
                and max(height, row_height) <= 1.5 * smaller
                and left - row_right <= 3 * smaller
                and right > row_right
                and horiz_overlap < 0.5 * smaller_width
            ):
                row_center_y = (row_top + row_bottom) / 2
                vert_union = max(1, max(bottom, row_bottom) - min(top, row_top))
                vert_iou = vert_overlap / vert_union
                score = (vert_iou, -abs(center_y - row_center_y), -max(0, left - row_right))
                if best_score is None or score > best_score:
                    best_score = score
                    best_index = index
        if best_index is not None:
            (row_left, row_top, row_right, row_bottom), row_text, members = rows[best_index]
            members.append((box, text))
            rows[best_index] = (
                (row_left, min(top, row_top), max(right, row_right), max(bottom, row_bottom)),
                # OCR drops the separator in the gap, so keep a neutral pause between fragments.
                f"{row_text}\u3000{text}",
                members,
            )
        else:
            rows.append((box, text, [(box, text)]))
    return rows


def _join_line_fragments(detected: list[tuple[Box, str]]) -> list[tuple[Box, str]]:
    """Rejoin one text line that OCR split at a dash, ellipsis or wide space."""
    return [(box, text) for box, text, _ in _join_line_fragments_with_members(detected)]


def _group_dialogue_lines_with_members(
    detected: list[tuple[Box, str]],
    *,
    lookup_name=None,
) -> list[tuple[Box, str, list[tuple[Box, str]]]]:
    """Keep neighboring subtitle lines together while tracking constituent raw OCR lines."""
    groups: list[list[tuple[Box, str, list[tuple[Box, str]]]]] = []
    first_group = 0
    for box, text, members in sorted(
        _join_line_fragments_with_members(detected), key=lambda item: (item[0][1], item[0][0]),
    ):
        if lookup_name is not None and lookup_name(text) is not None:
            groups.append([(box, text, members)])
            first_group = len(groups)
            continue
        left, top, right, bottom = box
        line_height = max(m_box[3] - m_box[1] for m_box, _ in members)
        for index in range(len(groups) - 1, first_group - 1, -1):
            group = groups[index]
            previous, _, prev_members = group[-1]
            other_left, other_top, other_right, other_bottom = previous
            other_height = other_bottom - other_top
            other_line_height = max(m_box[3] - m_box[1] for m_box, _ in prev_members)
            smaller = min(line_height, other_line_height)
            overlap = min(right, other_right) - max(left, other_left)
            if (
                len(group) < 3
                and -0.55 * smaller <= top - other_bottom <= 0.75 * smaller
                and top > other_top + 0.45 * other_height
                and bottom > other_bottom
                and max(line_height, other_line_height) <= 1.5 * smaller
                and (
                    overlap >= 0.5 * min(right - left, other_right - other_left)
                    or (right > other_left and other_right > left and abs(left - other_left) <= 1.5 * smaller)
                )
            ):
                group.append((box, text, members))
                break
        else:
            groups.append([(box, text, members)])

    return [
        (
            (min(box[0] for box, _, _ in group), group[0][0][1],
             max(box[2] for box, _, _ in group), max(box[3] for box, _, _ in group)),
            "\n".join(text for _, text, _ in group),
            [raw for _, _, members in group for raw in members],
        )
        for group in groups
    ]


def _group_dialogue_lines(detected: list[tuple[Box, str]], *, lookup_name=None) -> list[tuple[Box, str]]:
    """Keep neighboring subtitle lines together without combining separate columns."""
    return [(box, text) for box, text, _ in _group_dialogue_lines_with_members(detected, lookup_name=lookup_name)]


def _split_speaker_box(detected, speaker_box):
    left, top, right, bottom = speaker_box
    name, dialogue = [], []
    for box, text in detected:
        x1, y1, x2, y2 = box
        if not text.strip():
            continue
        box_area = max(1, (x2 - x1) * (y2 - y1))
        inter_area = max(0, min(x2, right) - max(x1, left)) * max(0, min(y2, bottom) - max(y1, top))
        if inter_area == 0:
            dialogue.append((box, text))
        elif inter_area >= 0.85 * box_area:
            name.append((box, text))
        else:
            return None
    name = _join_line_fragments(name)
    return (name, dialogue) if len(name) == 1 else None


def _vision_text_regions_with_members(
    detections, role,
) -> list[tuple[Box, list[Box]]]:
    """Join nearby fragments before Vision while tracking constituent detection boxes."""
    rows: list[tuple[Box, list[Box]]] = []
    for box, _ in sorted(detections, key=lambda item: (item[0][1], item[0][0])):
        left, top, right, bottom = box
        height = bottom - top
        for index, ((x1, y1, x2, y2), members) in enumerate(rows):
            gap = max(left - x2, x1 - right, 0)
            overlap = min(bottom, y2) - max(top, y1)
            smaller = min(height, y2 - y1)
            if overlap >= smaller * .6 and gap <= smaller * .8 and max(height, y2 - y1) <= smaller * 1.5:
                members.append(box)
                rows[index] = (
                    (min(left, x1), min(top, y1), max(right, x2), max(bottom, y2)),
                    members,
                )
                break
        else:
            rows.append((box, [box]))
    if role == "dialogue":
        grouped = _group_dialogue_lines_with_members(
            [(row_box, str(idx)) for idx, (row_box, _) in enumerate(rows)],
        )
        regions = [
            (
                group_box,
                sorted(
                    (det_box for _, raw_idx in raw_members for det_box in rows[int(raw_idx)][1]),
                    key=lambda b: (b[1], b[0]),
                ),
            )
            for group_box, _, raw_members in grouped
        ]
    else:
        regions = [
            (row_box, sorted(members, key=lambda b: (b[1], b[0])))
            for row_box, members in rows
        ]
    return sorted(regions, key=lambda item: (item[0][1], item[0][0]))


def _vision_text_regions(detections, role):
    """Join nearby fragments before asking Vision to read a dialogue block."""
    return [box for box, _ in _vision_text_regions_with_members(detections, role)]


@dataclass(frozen=True)
class _DialogueTurn:
    crop_index: int
    box: Box
    updated_at: float
    context: tuple[str, str, str]

    def continues(self, crop_index, box, speaker, text, recent, now):
        old_speaker, old_text, old_translation = self.context
        old_canon = canonical_live_key(old_text) or old_text
        if (
            crop_index != self.crop_index or speaker != old_speaker
            or (recent.get(old_text) != old_translation and recent.get(old_canon) != old_translation)
            or now - self.updated_at > _DIALOGUE_EXTENSION_SECONDS
        ):
            return False

        old_clean = " ".join(old_text.split())
        new_clean = " ".join(text.split())
        old_core = canonical_live_key(old_text)
        new_core = canonical_live_key(text)
        if old_core and new_core:
            if len(new_core) <= len(old_core) or not new_core.startswith(old_core):
                return False
            suffix_core = new_core[len(old_core):]
            has_new_content = bool(suffix_core)
        else:
            suffix = new_clean[len(old_clean):]
            if not suffix or not new_clean.startswith(old_clean):
                return False
            has_new_content = any(character.isalnum() for character in suffix)
        sentence = old_clean.rstrip(" \"'”’」』）)]】〉》")
        if sentence.endswith((".", "!", "?", "。", "！", "？", "…")) and has_new_content:
            return False

        left, top, right, bottom = box
        old_left, old_top, old_right, old_bottom = self.box
        overlap = min(right, old_right) - max(left, old_left)
        return (
            overlap >= .5 * min(right - left, old_right - old_left)
            and abs(top - old_top) <= .5 * min(bottom - top, old_bottom - old_top)
        )


@dataclass(frozen=True)
class _OcrPreview:
    frame: Frame
    index: int
    generation: int
    revision: int
    models: _Models
    future: Future


class LiveTranslationSession:
    """A latest-frame pipeline. Only ``poll()`` delivers updates to the UI."""

    def __init__(
        self,
        model_factory: Callable[[], _Models],
        *,
        capture_fps: float = 30,
        capture_factory: Callable[[], AbstractContextManager[_Capture]] | None = None,
        frame_crop: WindowCrop | None = None,
        group_dialogue: bool = False,
        frame_crops: tuple[tuple[WindowCrop, str, str], ...] = (),
        history_turns: int = 0,
        once_timeout: float = 5,
        post_translation_delay_ms: int = 0,
        use_vision: bool = False,
        prepare_models: bool = False,
        game_dictionary: GameDictionary | None = None,
        game_script: GameScript | None = None,
        on_update: Callable[[], None] | None = None,
    ):
        if not isfinite(capture_fps) or capture_fps <= 0:
            raise ValueError('capture_fps must be finite and positive')
        self._interval = 1 / capture_fps
        if not isfinite(once_timeout) or once_timeout <= 0:
            raise ValueError('once_timeout must be finite and positive')
        self._once_timeout = once_timeout
        self._model_factory = model_factory
        self._capture_factory = capture_factory if capture_factory is not None else _open_desktop
        self._frame_crop = frame_crop
        self._group_dialogue = group_dialogue
        self._use_vision = use_vision
        self._prepare_models = prepare_models
        self._game_dictionary = game_dictionary if group_dialogue and not use_vision else None
        self._dictionary_revision = self._game_dictionary.revision if self._game_dictionary is not None else None
        self._dictionary_refresh: tuple[int, int, int] | None = None
        self._game_script = game_script
        self._script_revision = game_script.revision if game_script is not None else 0
        self._script_refresh = False
        self._temp_refresh = False
        self._qwen_temperature: float | None = None
        self._cache_clear_revision = 0
        self._speaker_cache: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._frame_crops = tuple(frame_crops)
        self._history_turns = history_turns
        self._post_translation_delay_ms = max(0, post_translation_delay_ms)
        self._render_serial = 0
        self._render_gate = None
        self._suppress_unchanged = False
        self._context_revision = 0
        self._live_cache_revision = 0
        self._state = Condition()
        self._closed = False
        self._generation = 0
        self._region: Region | None = None
        self._once_id: int | None = None
        self._once_needs_frame = False
        self._completed_once: tuple[Region, int, Frame] | None = None
        self._last_captured: Frame | None = None
        self._last_capture_box: Box | None = None
        self._completed_context_frame: Frame | None = None
        self._pending_frame: Frame | None = None
        self._pending_capture_box: Box | None = None
        self._waiting_for_ocr_sample = False
        self._update: LiveUpdate | None = None
        self._on_update = on_update
        self._models: _Models | None = None
        self._inflight_models: _Models | None = None
        self._inflight_signature: TextStrokeSignature | None = None
        self._inflight_cancelled = False
        self._ocr_preview: _OcrPreview | None = None
        self._preview_checked: Frame | None = None
        self._active_frame: Frame | None = None
        self._active_ocr_index = 0
        self._active_ocr_text: tuple[str, ...] = ()
        self._preparing_models = False
        self._model_close_thread: Thread | None = None

        Thread(target=self._capture, name='live-capture', daemon=True).start()
        self._inference_thread = Thread(target=self._analyse, name='live-inference', daemon=True)
        self._inference_thread.start()

    _capture_inflight = staticmethod(capture_inflight_request)

    @staticmethod
    def _invoke_cancel(models: _Models | None, request_id: int | None = None) -> None:
        cancel_inflight_request(
            models, request_id, log=_LOG, message="Error cancelling live translation models",
        )

    @contextmanager
    def _track_inflight(
        self,
        models: _Models,
        analysis: tuple[int, int | None] | None = None,
        *,
        stroke_signature: TextStrokeSignature | None = None,
    ):
        with self._state:
            if analysis is not None and not self._analysis_is_current(analysis):
                raise LiveRequestCancelled("Stale live inference request cancelled")
            self._inflight_models = models
            self._inflight_signature = stroke_signature
            self._inflight_cancelled = False
        try:
            yield
            with self._state:
                if analysis is not None and not self._analysis_is_current(analysis):
                    raise LiveRequestCancelled("Stale live inference result discarded")
                preview = None if self._inflight_cancelled else self._pending_preview()
            if preview is not None and not preview.future.done():
                # Never block capture or the pipe reader while confirming a changed frame.
                wait([preview.future], timeout=_PREVIEW_CONFIRM_SECONDS)
        finally:
            with self._state:
                superseded = self._inflight_cancelled or self._preview_replaces_dialogue()
                stale = analysis is not None and not self._analysis_is_current(analysis)
                if self._inflight_models is models:
                    self._inflight_models = None
                    self._inflight_signature = None
                    self._inflight_cancelled = False
        if superseded or stale:
            raise LiveRequestCancelled("Dialogue changed during translation")

    @contextmanager
    def _commit_result(self, analysis):
        with self._state:
            if analysis is not None and not self._analysis_is_current(analysis):
                raise LiveRequestCancelled("Stale live inference result discarded")
            yield

    def start(self, region: Region, *, reset_context=True) -> None:
        if region[2] <= 0 or region[3] <= 0:
            raise ValueError('Live translation needs a positive region width and height')
        inflight = (None, None)
        with self._state:
            if not self._closed:
                self._set_region(region, reset_context=reset_context)
                inflight = self._capture_inflight(self._inflight_models)
        self._invoke_cancel(*inflight)

    def request_once(self, region: Region) -> int | None:
        """Queue one frame and return its completion ID, or None if busy."""
        if region[2] <= 0 or region[3] <= 0:
            raise ValueError('Live translation needs a positive region width and height')
        with self._state:
            if self._closed or self._region is not None:
                return None
            self._set_region(region, reset_context=False)
            self._once_id = self._generation
            self._once_needs_frame = True
            inflight = self._capture_inflight(self._inflight_models)
            request_id = self._once_id
        self._invoke_cancel(*inflight)
        return request_id

    def move(self, region: Region) -> None:
        with self._state:
            if self._region is not None:
                if region[2:] != self._region[2:]:
                    raise ValueError("Moving live capture requires the same region size")
                self._region = region
            if self._update is not None:
                self._update = replace(self._update, region=region)

    def stop(self, *, reset_context=True) -> None:
        with self._state:
            self._set_region(None, reset_context=reset_context)
            inflight = self._capture_inflight(self._inflight_models)
        self._invoke_cancel(*inflight)

    def configure_live(self, *, frame_crop, frame_crops, history_turns, post_translation_delay_ms) -> None:
        inflight = (None, None)
        with self._state:
            frame_crops = tuple(frame_crops)
            delay = max(0, post_translation_delay_ms)
            crop_changed = (frame_crop, frame_crops) != (self._frame_crop, self._frame_crops)
            if not crop_changed and (history_turns, delay) == (self._history_turns, self._post_translation_delay_ms):
                return
            delay_only = not crop_changed and history_turns == self._history_turns
            self._frame_crop, self._frame_crops = frame_crop, frame_crops
            self._history_turns, self._post_translation_delay_ms = history_turns, delay
            if delay_only:
                self._render_gate = None
                self._state.notify_all()
                return
            self._generation += 1
            if crop_changed:
                self._context_revision += 1
                self._live_cache_revision = max(self._live_cache_revision + 1, self._context_revision)
                self._suppress_unchanged = False
                self._speaker_cache.clear()
                self._completed_once = None
            preserve_once = not crop_changed and self._update is not None and self._update.request_id is not None
            if self._once_id is None:
                self._last_captured = None
                self._last_capture_box = None
            # An active one-shot reuses its snapshot under the new settings.
            self._pending_frame = self._last_captured
            self._pending_capture_box = self._last_capture_box
            self._completed_context_frame = None
            self._waiting_for_ocr_sample = False
            if not preserve_once:
                self._update = None
            self._render_gate = None
            inflight = self._capture_inflight(self._inflight_models)
            self._state.notify_all()
        self._invoke_cancel(*inflight)

    def configure_temperature(self, temperature: float) -> None:
        normalized = normalize_qwen_temperature(temperature)
        inflight = (None, None)
        with self._state:
            if self._closed:
                return
            self._qwen_temperature = normalized
            models = self._models
            if models is not None:
                set_temp = getattr(models, "set_qwen_temperature", None)
                if callable(set_temp):
                    set_temp(normalized)
            self._cache_clear_revision += 1
            self._generation += 1
            self._live_cache_revision = max(self._live_cache_revision + 1, self._context_revision)
            self._completed_once = None
            if self._region is not None:
                preserve_once = self._update is not None and self._update.request_id is not None
                self._suppress_unchanged = False
                self._completed_context_frame = None
                self._waiting_for_ocr_sample = False
                self._render_gate = None
                if not preserve_once:
                    self._update = None
                if self._last_captured is not None:
                    self._pending_frame = self._last_captured
                    self._pending_capture_box = self._last_capture_box
                    self._temp_refresh = True
                inflight = self._capture_inflight(self._inflight_models)
                self._state.notify_all()
        self._invoke_cancel(*inflight)

    def acknowledge_render(self, render_id: int) -> None:
        with self._state:
            if (self._render_gate is not None and self._render_gate[0] == render_id
                    and self._render_gate[1] is None):
                self._render_gate = (render_id, perf_counter() + self._post_translation_delay_ms / 1000)
                self._state.notify_all()

    def _notify_update(self) -> None:
        callback = self._on_update
        if callback is not None:
            try:
                callback()
            except Exception:
                _LOG.debug("Error in live update notification callback", exc_info=True)

    def _set_update_locked(self, update: LiveUpdate) -> None:
        self._update = update

    def _publish_live(self, lines, token_count, *, tokens_per_second=None, latency_ms=None):
        render_id = None
        if lines and self._post_translation_delay_ms > 0:
            self._render_serial += 1
            render_id = self._render_serial
            self._render_gate = (render_id, None)
        self._update = LiveUpdate(
            self._region, lines, token_count=token_count, render_id=render_id,
            tokens_per_second=tokens_per_second, latency_ms=latency_ms,
        )

    def clear(self) -> None:
        inflight = (None, None)
        with self._state:
            if self._region is not None and self._once_id is None:
                self._generation += 1
                self._render_gate = None
                self._suppress_unchanged = True
                self._pending_frame = None
                self._pending_capture_box = None
                self._waiting_for_ocr_sample = False
                self._update = LiveUpdate(self._region, ())
                inflight = self._capture_inflight(self._inflight_models)
                self._state.notify_all()
        self._notify_update()
        self._invoke_cancel(*inflight)

    def clear_context(self) -> None:
        inflight = (None, None)
        with self._state:
            self._context_revision += 1
            self._speaker_cache.clear()
            if self._region is None or not self._is_contextual():
                return

            if self._once_id is not None:
                # Keep the snapshot and request ID even if the screen has changed.
                self._pending_frame = self._last_captured
                self._pending_capture_box = self._last_capture_box
            else:
                if self._update is not None and not self._suppress_unchanged:
                    self._update = None
                    self._render_gate = None
                    self._completed_context_frame = None
                    self._live_cache_revision = max(self._live_cache_revision + 1, self._context_revision)
                # Leave completed, displayed dialogue on screen without adding it
                # back to history. Replay only a frame with unfinished work.
                if self._last_captured is not self._completed_context_frame:
                    self._pending_frame = self._last_captured
                    self._pending_capture_box = self._last_capture_box
            inflight = self._capture_inflight(self._inflight_models)
            self._state.notify_all()
        self._invoke_cancel(*inflight)

    def refresh_game_dictionary(self) -> int | None:
        """Apply saved entries to the current frame. Return the one-shot ID if replaying one."""
        inflight = (None, None)
        with self._state:
            dictionary = self._game_dictionary
            if self._closed or dictionary is None:
                return None
            new_revision = dictionary.revision
            if new_revision == self._dictionary_revision:
                return None
            self._dictionary_revision = new_revision
            previous = self._dictionary_refresh
            if previous is None or previous[0] != self._generation:
                previous = self._generation, self._context_revision, self._live_cache_revision
            self._generation += 1
            self._dictionary_refresh = self._generation, previous[1], previous[2]
            self._context_revision += 1
            self._live_cache_revision = max(self._live_cache_revision + 1, self._context_revision)
            # Confirmed names supersede auto translations, including after a later deletion.
            for key in tuple(self._speaker_cache):
                if dictionary.speaker(key[0]) is not None:
                    del self._speaker_cache[key]
            self._update = None
            self._render_gate = None
            self._waiting_for_ocr_sample = False
            self._completed_context_frame = None
            if self._region is None and self._completed_once is not None:
                self._region, self._once_id, self._last_captured = self._completed_once
                self._last_capture_box = None
            self._pending_frame = self._last_captured
            self._pending_capture_box = self._last_capture_box
            inflight = self._capture_inflight(self._inflight_models)
            request_id = self._once_id
            self._state.notify_all()
        self._invoke_cancel(*inflight)
        return request_id

    def refresh_game_script(self) -> int | None:
        """Apply saved script entries to the current frame. Return the one-shot ID if replaying one."""
        inflight = (None, None)
        with self._state:
            script = self._game_script
            if self._closed or script is None:
                return None
            new_revision = script.revision
            if new_revision == self._script_revision:
                return None
            self._script_revision = new_revision
            self._generation += 1
            self._live_cache_revision = max(self._live_cache_revision, self._context_revision) + 1
            self._update = None
            self._render_gate = None
            self._waiting_for_ocr_sample = False
            self._completed_context_frame = None
            if self._region is not None and self._once_id is None:
                if self._last_captured is not None:
                    self._pending_frame = self._last_captured
                    self._pending_capture_box = self._last_capture_box
                    self._script_refresh = True
            elif self._region is None and self._completed_once is not None:
                self._region, self._once_id, self._last_captured = self._completed_once
                self._last_capture_box = None
                self._pending_frame = self._last_captured
                self._pending_capture_box = None
                self._script_refresh = True
            elif self._once_id is not None:
                self._pending_frame = self._last_captured
                self._pending_capture_box = self._last_capture_box
                self._script_refresh = True
            inflight = self._capture_inflight(self._inflight_models)
            request_id = self._once_id
            self._state.notify_all()
        self._invoke_cancel(*inflight)
        return request_id

    def poll(self) -> LiveUpdate | None:
        with self._state:
            update, self._update = self._update, None
            return update if (self._dictionary_is_current() and self._script_is_current()) else None

    @property
    def inference_phase(self) -> str | None:
        with self._state:
            if self._region is None or self._models is None:
                return None
            return getattr(self._models, "inference_phase", None)

    @property
    def model_startup_pending(self) -> bool:
        with self._state:
            return self._prepare_models and (
                self._preparing_models or self._models is None or self._models.qwen_startup_pending
            )

    def close(self) -> None:
        inflight = (None, None)
        with self._state:
            self._closed = True
            self._set_region(None)
            inflight = self._capture_inflight(self._inflight_models)
            models, self._models = self._models, None
            if models is not None:
                # Close can interrupt a model subprocess while it is serving an inference request.
                self._model_close_thread = Thread(target=self._close_models, args=(models,),
                                                  name='live-model-close', daemon=False)
                self._model_close_thread.start()
        self._invoke_cancel(*inflight)

    @property
    def model_shutdown_complete(self) -> bool:
        """Whether inference and asynchronous model cleanup have both stopped."""
        with self._state:
            cleanup = self._model_close_thread
            return self._closed and not self._inference_thread.is_alive() and (
                cleanup is None or not cleanup.is_alive()
            )

    def _set_region(self, region: Region | None, *, reset_context=True, preserve_speaker_cache=False) -> None:
        # All shared state changes here occur under the condition lock.
        self._generation += 1
        self._render_gate = None
        self._dictionary_refresh = None
        dictionary_changed = False
        script_changed = False
        if region is not None:
            if self._game_dictionary is not None and self._game_dictionary.revision != self._dictionary_revision:
                self._dictionary_revision = self._game_dictionary.revision
                dictionary_changed = True
            if self._game_script is not None and self._game_script.revision != self._script_revision:
                self._script_revision = self._game_script.revision
                script_changed = True
        if reset_context:
            self._context_revision += 1
            self._live_cache_revision = max(self._live_cache_revision + 1, self._context_revision)
            self._suppress_unchanged = False
            if not preserve_speaker_cache:
                self._speaker_cache.clear()
        elif dictionary_changed:
            self._context_revision += 1
            self._live_cache_revision = max(self._live_cache_revision + 1, self._context_revision)
        elif script_changed:
            self._live_cache_revision = max(self._live_cache_revision + 1, self._context_revision)
        if dictionary_changed and self._speaker_cache:
            for key in tuple(self._speaker_cache):
                if self._game_dictionary.speaker(key[0]) is not None:
                    del self._speaker_cache[key]
        self._region = region
        self._once_id = None
        self._once_needs_frame = False
        self._completed_once = None
        self._last_captured = None
        self._active_frame = None
        self._ocr_preview = None
        self._preview_checked = None
        self._last_capture_box = None
        self._completed_context_frame = None
        self._pending_frame = None
        self._pending_capture_box = None
        self._waiting_for_ocr_sample = False
        self._script_refresh = False
        self._temp_refresh = False
        self._update = None
        self._state.notify_all()

    def _fail(self, generation: int, operation: str, error: Exception, *, revision: int | None = None) -> None:
        with self._state:
            if self._analysis_is_current((generation, revision)) and self._region is not None:
                update = LiveUpdate(
                    self._region, (), f'{operation}: {str(error) or type(error).__name__}',
                    request_id=self._once_id,
                )
                self._set_region(None, reset_context=self._once_id is None, preserve_speaker_cache=True)
                self._update = update

    def _capture(self) -> None:
        while True:
            with self._state:
                self._state.wait_for(lambda: self._closed or (
                    self._region is not None and (self._once_id is None or self._once_needs_frame)
                ))
                region = self._region
                generation = self._generation
                request_id = self._once_id
                if region is None:
                    return
            try:
                with self._capture_factory() as capture:
                    if request_id is not None:
                        frame = self._capture_once(capture, region, request_id)
                    else:
                        self._capture_frames(capture, region)
                if request_id is not None and frame is not None:
                    with self._state:
                        if request_id == self._once_id:
                            self._once_needs_frame = False
                            self._last_captured = self._pending_frame = frame
                            self._last_capture_box = self._pending_capture_box = None
                            self._state.notify_all()
            except Exception as error:
                with self._state:
                    if request_id is not None:
                        if request_id != self._once_id:
                            continue
                        generation = self._generation
                    self._fail(generation, 'Screen capture failed', error)

    def _capture_crop_box(self, size):
        if self._frame_crops:
            if any(crop is None for crop, _, _ in self._frame_crops):
                return None
            boxes = [crop.box(*size) for crop, _, _ in self._frame_crops]
            return (
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[2] for b in boxes),
                max(b[3] for b in boxes),
            )
        if self._frame_crop:
            return self._frame_crop.box(*size)
        return None

    def _diff_boxes(self, size) -> tuple[Box, ...]:
        """Return active crop boxes for pixel-diff checks, or empty for full-region."""
        if self._frame_crops:
            if any(crop is None for crop, _, _ in self._frame_crops):
                return ()
            return tuple(crop.box(*size) for crop, _, _ in self._frame_crops)
        if self._frame_crop:
            return (self._frame_crop.box(*size),)
        return ()

    def _is_contextual(self):
        return bool(self._frame_crops or self._history_turns or self._use_vision or self._game_dictionary is not None)

    @staticmethod
    def _crop_frame(frame, box):
        left, top, right, bottom = box
        return np.ascontiguousarray(frame[top:bottom, left:right])

    @staticmethod
    def _crops_equal(first: Frame, second: Frame, boxes: tuple[Box, ...]) -> bool:
        """Compare whole frames or only the active crop slices between two frames."""
        if first.shape != second.shape:
            return False
        if not boxes:
            return np.array_equal(first, second)
        return all(
            np.array_equal(first[top:bottom, left:right], second[top:bottom, left:right])
            for left, top, right, bottom in boxes
        )

    @staticmethod
    def _supports_crop_box(capture: object) -> bool:
        grab = getattr(capture, "grab", None)
        if grab is None:
            return False
        try:
            parameters = inspect.signature(grab).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(
            (
                parameter.name == "crop_box"
                and parameter.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
            or parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )

    def _capture_once(self, capture: _Capture, region: Region, request_id: int) -> Frame | None:
        timeout = perf_counter() + self._once_timeout
        while True:
            with self._state:
                if request_id != self._once_id:
                    return None
            frame = capture.grab(region)
            if frame is not None and frame.shape[:2] == (region[3], region[2]):
                # Keep the full snapshot so analysis can crop it using the current settings.
                return frame
            remaining = timeout - perf_counter()
            if remaining <= 0:
                raise TimeoutError('Timed out waiting for a matching frame from the capture source.')
            sleep(min(self._interval, remaining))

    def _prefetch_pending(self, models, frame, boxes):
        """Called under _state after two matching samples. Never wait for OCR here."""
        prefetch = getattr(models, "prefetch_ocr", None)
        if (prefetch is None or self._active_frame is None or frame is self._active_frame
                or (len(self._frame_crops) > 1 and not boxes)):
            return
        if self._preview_checked is frame:
            return
        # Ignore small capture jitter just as foreground OCR does. A saturated
        # preview slot is retried on the next tick for the newest frame only.
        self._preview_checked = frame
        gate = CropOcrGate()
        index, tile = 0, frame
        if boxes:
            for index, (left, top, right, bottom) in enumerate(boxes):
                tile = frame[top:bottom, left:right]
                if gate._different(tile, self._active_frame[top:bottom, left:right]):
                    break
            else:
                return
        elif not gate._different(frame, self._active_frame):
            return
        future = prefetch(tile)
        if future is None:
            self._preview_checked = None
        else:
            self._ocr_preview = _OcrPreview(
                frame, index, self._generation, self._context_revision, models, future,
            )

    def _read_ocr(self, models, tile, frame, index):
        with self._state:
            preview = self._ocr_preview
            if (preview is not None and frame is preview.frame and preview.index == index
                    and preview.generation == self._generation and preview.revision == self._context_revision
                    and preview.models is models):
                self._ocr_preview = None
            else:
                preview = None
        rows = models.finish_ocr(preview.future, tile) if preview else models.ocr(tile)
        self._active_ocr_index = index
        self._active_ocr_text = tuple(text for _, text in rows)
        return rows

    def _capture_frames(self, capture: _Capture, region: Region) -> None:
        size = region[2:]
        supports_crop_box = self._supports_crop_box(capture)
        while True:
            with self._state:
                region = self._region
                if region is None or region[2:] != size or self._once_id is not None:
                    return
                generation = self._generation
                previous = self._last_captured
                box = self._capture_crop_box(size)
                if box is not None and self._frame_crops and len(self._frame_crops) > 1:
                    ux1, uy1 = box[0], box[1]
                    diff_boxes = tuple(
                        (b[0] - ux1, b[1] - uy1, b[2] - ux1, b[3] - uy1)
                        for b in self._diff_boxes(size)
                    )
                else:
                    diff_boxes = () if box is not None else self._diff_boxes(size)

            deadline = perf_counter() + self._interval
            try:
                if box is not None and supports_crop_box:
                    frame = capture.grab(region, crop_box=box)
                else:
                    frame = capture.grab(region)
                    if frame is not None and box is not None:
                        frame = self._crop_frame(frame, box)
                changed = frame is not None and (
                    previous is None or not self._crops_equal(previous, frame, diff_boxes)
                )
            except Exception as error:
                self._fail(generation, 'Screen capture failed', error)
                return

            inflight_to_cancel = (None, None)
            with self._state:
                if generation == self._generation:
                    if frame is not None:
                        if changed:
                            self._last_captured = frame
                            self._last_capture_box = box
                        if changed or self._waiting_for_ocr_sample:
                            # Another capture can confirm stability even with identical pixels.
                            self._pending_frame = self._last_captured
                            self._pending_capture_box = self._last_capture_box
                            self._state.notify_all()
                    elif self._waiting_for_ocr_sample and self._last_captured is not None:
                        # Static WGC windows stop delivering frames once pixels settle.
                        self._pending_frame = self._last_captured
                        self._pending_capture_box = self._last_capture_box
                        self._state.notify_all()
                    sample = frame if frame is not None else self._last_captured
                    if changed:
                        self._ocr_preview = None
                        self._preview_checked = None
                    if (not changed and self._pending_frame is not None and self._inflight_models is not None
                            and not self._use_vision and not self._inflight_cancelled):
                        self._prefetch_pending(self._inflight_models, self._pending_frame, diff_boxes)
                    if (
                        sample is not None
                        and self._inflight_models is not None
                        and self._once_id is None
                        and self._inflight_signature is not None
                        and (self._preview_replaces_dialogue()
                             or self._inflight_signature.should_cancel(sample, perf_counter()))
                    ):
                        inflight_to_cancel = self._capture_inflight(self._inflight_models)
                        if inflight_to_cancel[1] is not None or not hasattr(
                            inflight_to_cancel[0], "active_request_id",
                        ):
                            self._inflight_signature = None
                            self._inflight_cancelled = True
                        else:
                            inflight_to_cancel = (None, None)
            if inflight_to_cancel[0] is not None:
                self._invoke_cancel(*inflight_to_cancel)

            # On Windows, sleep uses a high-resolution timer. A condition timeout
            # rounds up to a system clock tick and can miss the 60 FPS interval.
            remaining = deadline - perf_counter()
            if remaining > 0:
                wait_fn = getattr(capture, "wait_for_frame", None) if frame is None else None
                if callable(wait_fn):
                    wait_fn(remaining)
                else:
                    sleep(remaining)

    def _pending_preview(self):
        preview = self._ocr_preview
        if (preview is None or preview.index != self._active_ocr_index
                or preview.models is not self._inflight_models or preview.frame is not self._pending_frame
                or preview.generation != self._generation or preview.revision != self._context_revision):
            return None
        return preview

    def _preview_replaces_dialogue(self):
        preview = self._pending_preview()
        if preview is None or not preview.future.done():
            return False
        rows = preview.future.result()
        return bool(rows) and tuple(text for _, text in rows) != self._active_ocr_text

    def _analysis_is_current(self, key: tuple[int, int | None]) -> bool:
        """Check the captured generation and, for contextual work, its history revision under lock."""
        generation, revision = key
        return (
            generation == self._generation and (revision is None or revision == self._context_revision)
            and self._dictionary_is_current() and self._script_is_current()
        )

    def _dictionary_is_current(self) -> bool:
        return self._game_dictionary is None or self._game_dictionary.revision == self._dictionary_revision

    def _script_is_current(self) -> bool:
        return self._game_script is None or self._game_script.revision == self._script_revision

    def _publish_partial(
        self,
        analysis: tuple[int, int | None],
        request_id: int | None,
        lines: tuple[TranslatedLine, ...],
        token_count: int | None = None,
    ) -> None:
        if not lines:
            return
        with self._state:
            if (self._inflight_cancelled or not self._analysis_is_current(analysis)
                    or self._region is None or self._render_gate is not None):
                return
            self._update = LiveUpdate(
                self._region,
                lines,
                token_count=token_count,
                request_id=request_id,
                is_partial=True,
            )
        self._notify_update()

    def _open_models(self, *, generation: int | None = None) -> _Models | None:
        models = self._model_factory()
        with self._state:
            if not self._closed and (generation is None or generation == self._generation):
                if self._qwen_temperature is not None:
                    set_temp = getattr(models, "set_qwen_temperature", None)
                    if callable(set_temp):
                        set_temp(self._qwen_temperature)
                self._models = models
                return models
        self._close_models(models)
        return None

    def _discard_models(self, models: _Models | None) -> None:
        with self._state:
            if models is None or self._models is not models:
                return
            self._models = None
        self._close_models(models)

    def _retry_worker_disconnect(self, error, analysis, retried_generation) -> int | None:
        if not isinstance(error, LiveWorkerDisconnected):
            return None
        with self._state:
            if analysis[0] == retried_generation or not self._analysis_is_current(analysis):
                return None
            # Roll back the unfinished pass and replay the latest frame with a new worker.
            self._generation += 1
            self._pending_frame = self._last_captured
            self._pending_capture_box = self._last_capture_box
            self._waiting_for_ocr_sample = False
            self._state.notify_all()
            return self._generation

    def _analyse(self) -> None:
        cache: OrderedDict[str, str] = OrderedDict()
        contextual_cache: OrderedDict[tuple, str] = OrderedDict()
        cached_script_revision = self._script_revision
        cached_clear_revision = self._cache_clear_revision
        pending_temp_retranslate = False
        history = deque(maxlen=self._history_turns)
        pre_round_history = deque(maxlen=self._history_turns)
        history_frame = None
        region_lines = []
        previous_tiles = []
        speakers = []
        crop_revisions = []
        context_revision = 0
        last_frame = None
        last_capture_box: Box | None = None
        last_analysis = None
        last_token_count = None
        previous_once = None
        committed_live = None
        gate_analysis = None
        ocr_gates = []
        retried_generation = None
        while True:
            with self._state:
                while not self._closed:
                    if self._render_gate is not None:
                        deadline = self._render_gate[1]
                        if deadline is None:
                            self._state.wait()
                            continue
                        remaining = deadline - perf_counter()
                        if remaining > 0:
                            self._state.wait(remaining)
                            continue
                        self._render_gate = None
                    preparing = self._prepare_models and self._region is not None and self._models is None
                    if preparing or self._pending_frame is not None:
                        break
                    self._state.wait()
                if self._closed:
                    return
                if preparing:
                    self._preparing_models = True
                    script_refresh = False
                    temp_refresh = False
                    frame_capture_box = None
                else:
                    frame, self._pending_frame = self._pending_frame, None
                    self._active_frame = frame
                    frame_capture_box, self._pending_capture_box = self._pending_capture_box, None
                    script_refresh, self._script_refresh = self._script_refresh, False
                    temp_refresh, self._temp_refresh = self._temp_refresh, False
                clear_revision = self._cache_clear_revision
                region = self._region
                generation = self._generation
                models = self._models
                request_id = self._once_id
                revision = self._context_revision
                live_cache_revision = self._live_cache_revision
                frame_crop, frame_crops = self._frame_crop, self._frame_crops
                history_turns = self._history_turns
                suppress_unchanged = self._suppress_unchanged
                waiting_for_sample = self._waiting_for_ocr_sample
                contextual = self._is_contextual()
                analysis = generation, revision if contextual else None
                dictionary_refresh = self._dictionary_refresh

            if preparing:
                try:
                    models = self._open_models(generation=generation)
                    if models is not None:
                        models.prepare()
                except Exception as error:
                    retry = self._retry_worker_disconnect(error, analysis, retried_generation)
                    if retry is None:
                        self._fail(generation, 'Live inference failed', error, revision=analysis[1])
                    else:
                        retried_generation = retry
                    self._discard_models(models)
                finally:
                    with self._state:
                        self._preparing_models = False
                        self._state.notify_all()
                continue

            def _frame_origin(img, cap_box):
                if cap_box is not None and img.shape[:2] == (cap_box[3] - cap_box[1], cap_box[2] - cap_box[0]):
                    return cap_box[0], cap_box[1], region[2], region[3]
                return 0, 0, img.shape[1], img.shape[0]

            if request_id is None and suppress_unchanged:
                same_frame = last_frame is not None and np.array_equal(last_frame, frame)
                if not same_frame and last_frame is not None and frame_crops:
                    ox_cur, oy_cur, w_cur, h_cur = _frame_origin(frame, frame_capture_box)
                    ox_prev, oy_prev, w_prev, h_prev = _frame_origin(last_frame, last_capture_box)
                    if (w_cur, h_cur) == (w_prev, h_prev):
                        same_frame = all(
                            np.array_equal(
                                self._crop_frame(
                                    last_frame,
                                    (b[0] - ox_prev, b[1] - oy_prev, b[2] - ox_prev, b[3] - oy_prev),
                                ) if crop else last_frame,
                                self._crop_frame(
                                    frame,
                                    (b[0] - ox_cur, b[1] - oy_cur, b[2] - ox_cur, b[3] - oy_cur),
                                ) if crop else frame,
                            )
                            for crop, _, _ in frame_crops
                            for b in (crop.box(w_cur, h_cur) if crop else (0, 0, w_cur, h_cur),)
                        )
                if not same_frame and last_frame is not None and frame_crop and not frame_crops:
                    box = frame_crop.box(*region[2:])
                    full_shape = (region[3], region[2])
                    if frame.shape[:2] == full_shape and last_frame.shape[:2] == full_shape:
                        same_frame = np.array_equal(self._crop_frame(last_frame, box), self._crop_frame(frame, box))
                    elif frame.shape[:2] == full_shape:
                        same_frame = np.array_equal(last_frame, self._crop_frame(frame, box))
                    elif last_frame.shape[:2] == full_shape:
                        same_frame = np.array_equal(self._crop_frame(last_frame, box), frame)
                if same_frame:
                    continue
                with self._state:
                    if not self._analysis_is_current(analysis):
                        continue
                    self._suppress_unchanged = False

            if history.maxlen != history_turns:
                if (history.maxlen == 0) != (history_turns == 0):
                    contextual_cache.clear()
                history = deque(history, maxlen=history_turns)
                pre_round_history = deque(pre_round_history, maxlen=history_turns)
            if context_revision != revision:
                history.clear()
                pre_round_history.clear()
                contextual_cache.clear()
                history_frame = None
                pending_temp_retranslate = False
                context_revision = revision

            if cached_clear_revision != clear_revision:
                cache.clear()
                contextual_cache.clear()
                previous_once = None
                committed_live = None
                pending_temp_retranslate = True
                cached_clear_revision = clear_revision

            if not waiting_for_sample and analysis == last_analysis and np.array_equal(last_frame, frame):
                continue

            reset_gates = gate_analysis != analysis
            if reset_gates:
                ocr_gates = [CropOcrGate() for _ in range(len(frame_crops) or 1)]
                gate_analysis = analysis
            observed_at = perf_counter()
            active_gate = None
            saved_contextual = None
            try:
                if models is None:
                    models = self._open_models()
                    if models is None:
                        return
                    with self._state:
                        if not self._analysis_is_current(analysis):
                            continue

                if contextual:
                    crops = frame_crops or ((frame_crop, "dialogue", ""),)
                    cache_history = history_turns if self._game_dictionary is not None else None
                    once_key = revision, region[2:], cache_history, self._script_revision
                    live_key = live_cache_revision, region[2:], crops, cache_history
                    generation_changed = last_analysis is None or generation != last_analysis[0]
                    refreshing_dict = (
                        generation_changed and dictionary_refresh is not None and dictionary_refresh[0] == generation
                    )
                    frame_retranslate = script_refresh or temp_refresh or pending_temp_retranslate
                    refreshing = refreshing_dict or frame_retranslate
                    if refreshing or cached_script_revision != self._script_revision:
                        contextual_cache.clear()
                        cached_script_revision = self._script_revision
                    prior_once_key = (dictionary_refresh[1], *once_key[1:]) if refreshing_dict else once_key
                    prior_live_key = (dictionary_refresh[2], *live_key[1:]) if refreshing_dict else live_key
                    if frame_retranslate or request_id is None or (
                        previous_once and previous_once[0] not in (once_key, prior_once_key)
                    ):
                        previous_once = None
                    # Only commit context from a completed, uncancelled round.
                    if frame_retranslate and history_frame is not None and np.array_equal(history_frame, frame):
                        round_history = deque(pre_round_history, maxlen=history_turns)
                    else:
                        round_history = history.copy()
                    analysis_changed = analysis != last_analysis
                    if frame_retranslate or analysis_changed:
                        if not frame_retranslate and previous_once is not None:
                            _, region_lines, previous_tiles, speakers, last_token_count = previous_once
                            region_lines, previous_tiles, speakers = (
                                region_lines.copy(), previous_tiles.copy(), speakers.copy()
                            )
                            crop_revisions = [revision] * len(crops)
                        elif not frame_retranslate and request_id is None and committed_live is not None and committed_live[0] in (
                            live_key, prior_live_key,
                        ):
                            _, region_lines, previous_tiles, speakers, last_token_count, crop_revisions = committed_live
                            region_lines, previous_tiles, speakers = (
                                region_lines.copy(), previous_tiles.copy(), speakers.copy()
                            )
                            crop_revisions = [revision] * len(crops) if refreshing_dict else crop_revisions.copy()
                        else:
                            region_lines = [()] * len(crops)
                            previous_tiles = [None] * len(crops)
                            speakers = [""] * len(crops)
                            crop_revisions = [revision] * len(crops)
                            last_token_count = None
                        if refreshing:
                            previous_tiles = [None] * len(crops)
                    if reset_gates and request_id is None:
                        for gate, previous in zip(ocr_gates, previous_tiles, strict=True):
                            if previous is not None:
                                gate.mark_recognized(previous)
                    saved_contextual = (
                        last_frame, last_capture_box, last_analysis,
                        region_lines.copy(), previous_tiles.copy(), speakers.copy(),
                        crop_revisions.copy(), last_token_count,
                    )
                    last_frame, last_capture_box, last_analysis = frame, frame_capture_box, analysis
                    cap_ox, cap_oy, cap_w, cap_h = _frame_origin(frame, frame_capture_box)
                    speaker = ""
                    waiting_for_speaker = False
                    changed_batch = False
                    for index, (crop, role, rules) in enumerate(crops):
                        with self._state:
                            if not self._analysis_is_current(analysis):
                                break
                        left, top, right, bottom = crop.box(cap_w, cap_h) if crop else (0, 0, cap_w, cap_h)
                        tile = frame[top - cap_oy:bottom - cap_oy, left - cap_ox:right - cap_ox]
                        speaker_box = crop.speaker_box if (
                            self._game_dictionary is not None and crop is not None and role == "dialogue"
                        ) else None
                        incoming_speaker = speaker if role == "dialogue" and speaker_box is None else ""
                        same_speaker = speakers[index] == incoming_speaker
                        gate = ocr_gates[index]
                        needs_ocr = (gate.observe(tile, observed_at) if request_id is None
                                     else not np.array_equal(previous_tiles[index], tile))
                        speaker_changed = not same_speaker and not gate.waiting_for_sample
                        if (speaker_changed or needs_ocr) and (
                            role != "dialogue" or speaker_box is not None or not waiting_for_speaker
                        ):
                            active_gate = gate if request_id is None else None

                            def publish_crop_partial(crop_lines, tokens, *, idx=index):
                                merged = tuple(
                                    line
                                    for row_index, rows in enumerate(region_lines)
                                    for line in (crop_lines if row_index == idx else rows)
                                )
                                self._publish_partial(
                                    analysis, request_id, merged, last_token_count if tokens is None else tokens,
                                )

                            previous_crop_lines = (
                                region_lines[index]
                                if (same_speaker and crop_revisions[index] == revision)
                                else ()
                            )
                            lines, tokens = self._translate_crop(
                                models, tile, index, role, rules, incoming_speaker, round_history,
                                previous_crop_lines, (left, top), cache, analysis,
                                speaker_box=speaker_box, publish_partial=publish_crop_partial,
                                capture_frame=frame if request_id is None else None,
                                capture_origin=(cap_ox, cap_oy),
                                contextual_cache=contextual_cache,
                            )
                            if request_id is None:
                                gate.mark_recognized(tile)
                            active_gate = None
                            changed_batch = True
                            previous_tiles[index] = tile
                            speakers[index] = incoming_speaker
                            region_lines[index] = lines
                            crop_revisions[index] = revision
                            if tokens is not None:
                                last_token_count = tokens
                            published_crop = False
                            with self._state:
                                if not self._analysis_is_current(analysis):
                                    break
                                if request_id is None and not refreshing and self._post_translation_delay_ms == 0:
                                    self._update = LiveUpdate(
                                        self._region, tuple(line for rows in region_lines for line in rows),
                                        token_count=last_token_count,
                                        tokens_per_second=getattr(models, "last_tokens_per_second", None),
                                        latency_ms=getattr(models, "last_latency_ms", None),
                                    )
                                    published_crop = True
                            if published_crop:
                                self._notify_update()
                        if role == "speaker" or speaker_box is not None:
                            speaker = " ".join(
                                line.translation for line in region_lines[index]
                                if role == "speaker" or line.role == "speaker"
                            )
                            waiting_for_speaker = request_id is None and gate.waiting_for_sample
                    if request_id is None:
                        published_live = False
                        with self._state:
                            if self._analysis_is_current(analysis):
                                if changed_batch and not (
                                    frame_retranslate and history_frame is not None and np.array_equal(history_frame, frame)
                                ):
                                    pre_round_history = history.copy()
                                    history_frame = frame
                                history = round_history
                                self._waiting_for_ocr_sample = any(gate.waiting_for_sample for gate in ocr_gates)
                                if not self._waiting_for_ocr_sample:
                                    retried_generation = None
                                    pending_temp_retranslate = False
                                    self._completed_context_frame = frame
                                committed_live = (
                                    live_key, region_lines.copy(), previous_tiles.copy(),
                                    speakers.copy(), last_token_count, crop_revisions.copy(),
                                )
                                reuse_visible_result = (
                                    generation_changed and not changed_batch and not suppress_unchanged
                                )
                                if (changed_batch and (refreshing or self._post_translation_delay_ms > 0)
                                        or reuse_visible_result):
                                    self._publish_live(
                                        tuple(line for rows in region_lines for line in rows),
                                        last_token_count,
                                        tokens_per_second=getattr(models, "last_tokens_per_second", None),
                                        latency_ms=getattr(models, "last_latency_ms", None),
                                    )
                                    published_live = True
                        if published_live:
                            self._notify_update()
                        continue
                    lines = tuple(line for rows in region_lines for line in rows)
                    token_count = last_token_count

                else:
                    crop_box = frame_crop.box(*region[2:]) if frame_crop else None
                    ocr_frame = self._crop_frame(frame, crop_box) if request_id is not None and crop_box else frame
                    if request_id is None:
                        gate = ocr_gates[0]
                        if reset_gates and suppress_unchanged and last_frame is not None:
                            reference = last_frame
                            if crop_box and last_frame.shape[:2] == (region[3], region[2]):
                                reference = self._crop_frame(last_frame, crop_box)
                            gate.mark_recognized(reference)
                        needs_ocr = gate.observe(ocr_frame, observed_at)
                        with self._state:
                            if not self._analysis_is_current(analysis):
                                continue
                            self._waiting_for_ocr_sample = gate.waiting_for_sample
                        if not needs_ocr:
                            continue
                        active_gate = gate
                    detected = self._read_ocr(models, ocr_frame, frame, 0)
                    sig = (
                        TextStrokeSignature.from_boxes(
                            ocr_frame, [b for b, _ in detected], check_interval=_STROKE_CHECK_INTERVAL,
                        )
                        if request_id is None else None
                    )
                    if crop_box:
                        left, top, _, _ = crop_box
                        detected = [
                            ((x1 + left, y1 + top, x2 + left, y2 + top), text)
                            for (x1, y1, x2, y2), text in detected
                        ]
                    with self._state:
                        if not self._analysis_is_current(analysis):
                            continue
                    if self._group_dialogue:
                        detected = _group_dialogue_lines(detected)
                    lines, token_count = self._translate_non_contextual(
                        models, detected, cache,
                        preserve_line_breaks=self._group_dialogue,
                        analysis=analysis,
                        publish_partial=lambda partial_lines, tokens: self._publish_partial(
                            analysis, request_id, partial_lines, tokens,
                        ),
                        stroke_signature=sig,
                    )
                    if request_id is None:
                        gate.mark_recognized(ocr_frame)
                        active_gate = None
            except LiveRequestCancelled:
                if contextual and saved_contextual is not None:
                    (
                        last_frame, last_capture_box, last_analysis,
                        region_lines, previous_tiles, speakers,
                        crop_revisions, last_token_count,
                    ) = saved_contextual
                    if request_id is None:
                        for gate_idx, gate in enumerate(ocr_gates):
                            prev_tile = previous_tiles[gate_idx] if gate_idx < len(previous_tiles) else None
                            if prev_tile is not None:
                                gate.mark_recognized(prev_tile)
                            else:
                                ocr_gates[gate_idx] = CropOcrGate()
                if request_id is None and active_gate is not None:
                    active_gate.cancel_candidate()
                with self._state:
                    if self._analysis_is_current(analysis):
                        self._waiting_for_ocr_sample = any(g.waiting_for_sample for g in ocr_gates)
                        if self._update is not None and self._update.is_partial:
                            self._update = None
                continue
            except RecoverableLiveModelError as error:
                _LOG.warning('Skipping frame after recoverable live inference error: %s', error)
                if request_id is not None:
                    self._fail(generation, 'Live inference failed', error, revision=analysis[1])
                else:
                    if active_gate is not None:
                        active_gate.cancel_candidate()
                    with self._state:
                        if self._analysis_is_current(analysis):
                            self._waiting_for_ocr_sample = any(g.waiting_for_sample for g in ocr_gates)
                            if self._update is not None and self._update.is_partial:
                                self._update = None
                continue
            except Exception as error:
                retry = self._retry_worker_disconnect(error, analysis, retried_generation)
                if retry is None:
                    self._fail(generation, 'Live inference failed', error, revision=analysis[1])
                else:
                    retried_generation = retry
                self._discard_models(models)
                continue

            published_final = False
            with self._state:
                if self._analysis_is_current(analysis):
                    retried_generation = None
                    pending_temp_retranslate = False
                    if token_count is not None or analysis != last_analysis:
                        last_token_count = token_count
                    last_tps = getattr(models, "last_tokens_per_second", None)
                    last_lat = getattr(models, "last_latency_ms", None)
                    last_frame, last_capture_box, last_analysis = frame, frame_capture_box, analysis
                    update = LiveUpdate(
                        self._region, lines, token_count=last_token_count, request_id=request_id,
                        tokens_per_second=last_tps, latency_ms=last_lat,
                    )
                    if request_id is not None:
                        if contextual:
                            if changed_batch and not (
                                frame_retranslate and history_frame is not None and np.array_equal(history_frame, frame)
                            ):
                                pre_round_history = history.copy()
                                history_frame = frame
                            history = round_history
                            previous_once = once_key, region_lines, previous_tiles, speakers, last_token_count
                        self._set_region(None, reset_context=False)
                        if self._game_dictionary is not None or self._game_script is not None:
                            self._completed_once = region, request_id, frame
                    if request_id is None:
                        self._waiting_for_ocr_sample = False
                        self._publish_live(
                            lines, last_token_count, tokens_per_second=last_tps, latency_ms=last_lat,
                        )
                    else:
                        self._update = update
                    published_final = True
            if published_final:
                self._notify_update()

    def _translate_crop(self, models, tile, crop_index, role, rules, speaker, history, previous, offset, cache, analysis,
                        *, speaker_box=None, publish_partial=None, capture_frame: Frame | None = None,
                        capture_origin: tuple[int, int] = (0, 0),
                        contextual_cache: OrderedDict | None = None):
        if self._use_vision:
            return self._translate_vision_crop(
                models, tile, crop_index, role, rules, speaker, history, previous, offset,
                analysis=analysis, publish_partial=publish_partial, capture_frame=capture_frame,
                capture_origin=capture_origin,
                contextual_cache=contextual_cache,
            )
        perf_on = live_perf.is_enabled()
        t_ocr0 = perf_counter() if perf_on else 0.0
        rows = self._read_ocr(models, np.ascontiguousarray(tile), capture_frame, crop_index)
        detected = [(box, strip_lone_surrogates(text)) for box, text in rows]
        if perf_on:
            live_perf.record(
                "ocr_crop",
                crop_index=crop_index,
                role=role,
                shape=list(tile.shape[:2]),
                boxes=len(detected),
                duration_ms=round((perf_counter() - t_ocr0) * 1000, 2),
            )
        name_lines, name_tokens = (), None
        if speaker_box is not None:
            height, width = tile.shape[:2]
            split = _split_speaker_box(detected, speaker_box.box(width, height))
            previous_names = tuple(line for line in previous if line.role == "speaker")
            speaker = ""
            if split is not None:
                names, dialogue = split
                name_lines, name_tokens = self._translate_ocr_lines(
                    models, names, crop_index, "speaker", rules, "", history,
                    previous_names, offset, cache, analysis,
                    publish_partial=publish_partial, tile=tile, capture_frame=capture_frame,
                    capture_origin=capture_origin,
                    contextual_cache=contextual_cache,
                )
                detected = dialogue
                if name_lines:
                    speaker = " ".join(line.translation for line in name_lines)
            previous_speaker = " ".join(line.translation for line in previous_names)
            previous = tuple(line for line in previous if line.role == "dialogue") if speaker == previous_speaker else ()
        has_dedicated_speaker = speaker_box is not None or any(
            crop_role == "speaker" for _, crop_role, *_ in self._frame_crops
        )
        member_boxes = None
        if self._group_dialogue and role == "dialogue":
            dictionary = self._game_dictionary
            grouped = _group_dialogue_lines_with_members(
                detected,
                lookup_name=(
                    dictionary.speaker
                    if dictionary is not None and not has_dedicated_speaker
                    else None
                ),
            )
            detected = [(box, text) for box, text, _ in grouped]
            member_boxes = [[m_box for m_box, _ in members] for _, _, members in grouped]
            if dictionary is not None and not has_dedicated_speaker and not speaker:
                names = [(box, dictionary.speaker(text)) for box, text in detected
                         if dictionary.speaker(text) is not None]
                if len(names) == 1:
                    (nx1, ny1, nx2, ny2), name = names[0]
                    dialogues = [box for box, text in detected if dictionary.speaker(text) is None]
                    # A confirmed standalone nameplate above the same dialogue column.
                    if dialogues and all(
                        0 <= box[1] - ny2 <= 3 * max(1, ny2 - ny1)
                        and min(nx2, box[2]) - max(nx1, box[0]) >= .5 * min(nx2 - nx1, box[2] - box[0])
                        for box in dialogues
                    ):
                        speaker = name
        else:
            detected.sort(key=lambda item: (item[0][1], item[0][0]))
        dialogue_partial = (
            (lambda dialogue_lines, tokens: publish_partial(name_lines + dialogue_lines, tokens))
            if publish_partial is not None and name_lines else publish_partial
        )
        lines, dialogue_tokens = self._translate_ocr_lines(
            models, detected, crop_index, role, rules, speaker, history, previous, offset, cache, analysis,
            publish_partial=dialogue_partial, tile=tile, capture_frame=capture_frame,
            capture_origin=capture_origin,
            contextual_cache=contextual_cache, member_boxes=member_boxes,
            allow_inline_speaker=not has_dedicated_speaker,
        )
        return name_lines + lines, name_tokens if dialogue_tokens is None else dialogue_tokens

    def _translate_ocr_lines(self, models, detected, crop_index, role, rules, speaker, history,
                             previous, offset, cache, analysis, *, publish_partial=None,
                             tile: Frame | None = None, capture_frame: Frame | None = None,
                             capture_origin: tuple[int, int] = (0, 0),
                             contextual_cache: OrderedDict | None = None,
                             member_boxes: list[list[Box]] | None = None,
                             allow_inline_speaker: bool = True):
        left, top = offset
        cap_ox, cap_oy = capture_origin
        detected = [((x1 + left, y1 + top, x2 + left, y2 + top), strip_lone_surrogates(source))
                    for (x1, y1, x2, y2), source in detected]
        if not self._group_dialogue and role == "dialogue":
            if capture_frame is not None:
                sig = TextStrokeSignature.from_boxes(
                    capture_frame,
                    [(b[0] - cap_ox, b[1] - cap_oy, b[2] - cap_ox, b[3] - cap_oy) for b, _ in detected],
                    check_interval=_STROKE_CHECK_INTERVAL,
                )
            elif tile is not None:
                sig = TextStrokeSignature.from_boxes(
                    tile,
                    [(b[0] - left, b[1] - top, b[2] - left, b[3] - top) for b, _ in detected],
                    check_interval=_STROKE_CHECK_INTERVAL,
                )
            else:
                sig = None
            return self._translate_non_contextual(
                models, detected, cache, analysis=analysis, publish_partial=publish_partial,
                stroke_signature=sig,
            )

        dictionary = self._game_dictionary
        script = self._game_script if (self._game_script is not None and self._game_script.entries) else None
        is_speaker = role == "speaker"
        is_name = dictionary is not None and is_speaker
        minimum_alnum = 1 if dictionary is not None or is_speaker else 2
        eligible_previous = [
            line for line in previous
            if not line._confirmed_name
            and line._speaker in (None, speaker) and line._rules in (None, rules)
            and assess_translation(line.source, line.translation).accepted
            and (dictionary is None or role != "dialogue"
                 or dictionary.dialogue(line.source, include_speaker_names=True) == line._glossary)
        ]
        previous_by_text = {
            (normalize_name(line.source) if is_speaker else
             (canonical_live_key(line.source) or normalize_live_text(line.source, True, minimum_alnum=minimum_alnum))): line
            for line in eligible_previous
        }
        recent: dict[str, str] = {}
        if history:
            for key, line in previous_by_text.items():
                if key:
                    recent[key] = line.translation
                if not is_speaker:
                    raw_norm = normalize_live_text(line.source, True, minimum_alnum=minimum_alnum)
                    if raw_norm:
                        recent[raw_norm] = line.translation
        lines = []
        token_count = None
        for entry_index, (box, source) in enumerate(detected):
            text = normalize_live_text(source, True, minimum_alnum=minimum_alnum)
            name_key = normalize_name(source) if is_speaker else None
            canon_key = (canonical_live_key(text or source) or text) if not is_speaker else None
            confirmed = (
                dictionary.speaker(source)
                if dictionary is not None and (is_speaker or allow_inline_speaker)
                else None
            )
            is_name = (dictionary is not None and is_speaker) or confirmed is not None
            script_hit = None
            if script is not None:
                script_hit = script.lookup(source)
                if script_hit is None and text:
                    script_hit = script.lookup(text)
            glossary = (
                dictionary.dialogue(source, include_speaker_names=True)
                if dictionary is not None and role == "dialogue" and confirmed is None and script_hit is None else ()
            )
            if not text and confirmed is None and script_hit is None and not (
                is_speaker and name_key and (name_key in _AMBIGUOUS_SPEAKERS or set(name_key) <= {"?"})
            ):
                continue
            prior_line = previous_by_text.get(name_key if is_speaker else canon_key)
            if script_hit is not None:
                translation = script_hit
                if (
                    history.maxlen and translation.strip() and role == "dialogue"
                    and (prior_line is None or prior_line.translation != translation)
                ):
                    turn_text = text or source.strip()
                    draft_index = (
                        self._continuing_turn(history, crop_index, box, speaker, turn_text, recent)
                        if recent else None
                    )
                    turn = _DialogueTurn(crop_index, box, perf_counter(), (speaker, turn_text, translation))
                    if draft_index is None:
                        if not self._same_as_last_turn(history, turn):
                            history.append(turn)
                    else:
                        history[draft_index] = turn
                if translation.strip():
                    lines.append(TranslatedLine(
                        box, source, translation, role="speaker" if is_name else "dialogue",
                        _confirmed_name=confirmed is not None, _glossary=glossary,
                    ))
                continue

            can_cache_speaker = (
                is_speaker and bool(name_key)
                and (history.maxlen == 0 or _cacheable_speaker(name_key))
            )
            speaker_cache_key = (name_key, rules) if can_cache_speaker else None
            translation = confirmed
            matched_source = source
            # 1. Exact canonical match in previous frame of the same crop.
            if (translation is None and prior_line is not None
                    and (not is_speaker or can_cache_speaker) and prior_line._glossary == glossary):
                translation = prior_line.translation
            # 2. Fuzzy OCR-noise match against spatially overlapping dialogue lines in previous frame.
            if translation is None and not is_speaker and canon_key:
                left1, top1, right1, bottom1 = box
                width1 = right1 - left1
                height1 = bottom1 - top1
                for prev_line in eligible_previous:
                    if prev_line.role != "dialogue" or prev_line._glossary != glossary:
                        continue
                    left2, top2, right2, bottom2 = prev_line.box
                    overlap = min(right1, right2) - max(left1, left2)
                    if (
                        overlap >= 0.5 * min(width1, right2 - left2)
                        and abs(top1 - top2) <= 0.5 * min(height1, bottom2 - top2)
                    ):
                        prev_canon = canonical_live_key(prev_line.source) or normalize_live_text(
                            prev_line.source, True, minimum_alnum=minimum_alnum,
                        )
                        if prev_canon and is_ocr_noise_variant(prev_canon, canon_key):
                            translation = prev_line.translation
                            matched_source = prev_line.source
                            break
            if confirmed is None and speaker_cache_key is not None:
                with self._state:
                    if not self._analysis_is_current(analysis):
                        return (), None
                    if translation is None:
                        translation = read_cached_translation(self._speaker_cache, speaker_cache_key)
                    elif speaker_cache_key in self._speaker_cache:
                        self._speaker_cache.move_to_end(speaker_cache_key)
            cache_draft_index = (
                self._continuing_turn(history, crop_index, box, speaker, text, recent)
                if role == "dialogue" and recent else None
            )
            ctx_key = (
                contextual_cache_key(
                    role, speaker, rules, source, glossary, tuple(
                        turn.context for index, turn in enumerate(history)
                        if index != cache_draft_index
                    ),
                )
                if (
                    not is_speaker
                    and self._group_dialogue
                    and contextual_cache is not None
                    and canon_key
                    and (len(canon_key) >= 6 or history.maxlen == 0)
                )
                else None
            )
            # 3. Multi-turn session contextual cache lookup.
            if translation is None and ctx_key is not None:
                translation = read_cached_translation(contextual_cache, ctx_key)
                if translation is not None and history.maxlen and translation.strip() and role == "dialogue":
                    draft_index = (
                        self._continuing_turn(history, crop_index, box, speaker, text, recent)
                        if recent else None
                    )
                    turn = _DialogueTurn(crop_index, box, perf_counter(), (speaker, text, translation))
                    if draft_index is None:
                        if not self._same_as_last_turn(history, turn):
                            history.append(turn)
                    else:
                        history[draft_index] = turn
            if translation is None:
                draft_index = None
                if self._group_dialogue:
                    if role == "dialogue" and recent:
                        draft_index = self._continuing_turn(history, crop_index, box, speaker, text, recent)
                    min_partial_len = (
                        len(history[draft_index].context[2].strip())
                        if draft_index is not None
                        else 0
                    )
                    options = {"glossary": glossary} if glossary else {}
                    call_kwargs: dict[str, object] = {}
                    perf_on = live_perf.is_enabled()
                    t_tr0 = perf_counter() if perf_on else 0.0
                    t_tr_ttft = 0.0
                    if publish_partial is not None and getattr(models, "supports_streaming", False):
                        line_role = "speaker" if is_name else "dialogue"

                        def handle_partial(
                            partial_text: str,
                            *,
                            _box=box,
                            _source=source,
                            _role=line_role,
                            _glossary=glossary,
                            _min_partial_len=min_partial_len,
                        ) -> None:
                            nonlocal t_tr_ttft
                            if not isinstance(partial_text, str) or not partial_text.strip():
                                return
                            if perf_on and t_tr_ttft == 0.0:
                                t_tr_ttft = perf_counter()
                            if _min_partial_len > 0 and len(partial_text.strip()) <= _min_partial_len:
                                return
                            partial_line = TranslatedLine(
                                _box, _source, partial_text, role=_role, _glossary=_glossary,
                            )
                            publish_partial((*lines, partial_line), getattr(models, "last_token_count", None))

                        call_kwargs = _supported_kwargs(models.translate_contextual, on_partial=handle_partial)
                    entry_members = (
                        member_boxes[entry_index]
                        if member_boxes is not None and len(member_boxes) == len(detected) and member_boxes[entry_index]
                        else None
                    )
                    if capture_frame is not None:
                        sig_boxes = (
                            [
                                (mx1 + left - cap_ox, my1 + top - cap_oy, mx2 + left - cap_ox, my2 + top - cap_oy)
                                for mx1, my1, mx2, my2 in entry_members
                            ]
                            if entry_members is not None
                            else [(box[0] - cap_ox, box[1] - cap_oy, box[2] - cap_ox, box[3] - cap_oy)]
                        )
                        sig = TextStrokeSignature.from_boxes(
                            capture_frame, sig_boxes, check_interval=_STROKE_CHECK_INTERVAL,
                        )
                    elif tile is not None:
                        sig_boxes = (
                            entry_members
                            if entry_members is not None
                            else [(box[0] - left, box[1] - top, box[2] - left, box[3] - top)]
                        )
                        sig = TextStrokeSignature.from_boxes(
                            tile, sig_boxes, check_interval=_STROKE_CHECK_INTERVAL,
                        )
                    else:
                        sig = None
                    with self._track_inflight(models, analysis, stroke_signature=sig):
                        translation = models.translate_contextual(
                            source if dictionary is not None and role == "dialogue" else (text or source.strip()),
                            role=role, rules=rules, speaker=speaker,
                            history=tuple(turn.context for index, turn in enumerate(history) if index != draft_index),
                            **options, **call_kwargs,
                        )
                    if not assess_translation(source, translation, glossary=glossary).accepted:
                        continue
                    if perf_on:
                        live_perf.record(
                            "translate_contextual",
                            crop_index=crop_index,
                            role=role,
                            chars_in=len(source),
                            chars_out=len(translation or ""),
                            ttft_ms=round((t_tr_ttft - t_tr0) * 1000, 2) if t_tr_ttft else None,
                            total_ms=round((perf_counter() - t_tr0) * 1000, 2),
                            tokens=getattr(models, "last_token_count", None),
                        )
                    with self._commit_result(analysis):
                        if ctx_key is not None and translation.strip():
                            remember_translation(
                                contextual_cache, ctx_key, translation, max_size=_CONTEXTUAL_CACHE_SIZE,
                            )
                        if speaker_cache_key is not None and translation.strip():
                            self._speaker_cache[speaker_cache_key] = translation
                            if len(self._speaker_cache) > _SPEAKER_CACHE_SIZE:
                                self._speaker_cache.popitem(last=False)
                    count = getattr(models, "last_token_count", None)
                    if count is not None:
                        token_count = count
                else:
                    translation = text
                if history.maxlen and translation.strip() and role == "dialogue":
                    turn = _DialogueTurn(crop_index, box, perf_counter(), (speaker, text, translation))
                    with self._commit_result(analysis):
                        if draft_index is None:
                            if not self._same_as_last_turn(history, turn):
                                history.append(turn)
                        else:
                            history[draft_index] = turn
            if translation.strip():
                lines.append(TranslatedLine(
                    box, matched_source, translation, role="speaker" if is_name else "dialogue",
                    _confirmed_name=confirmed is not None, _glossary=glossary,
                    _speaker=speaker, _rules=rules,
                ))
        return tuple(lines), token_count

    def _translate_vision_crop(self, models, tile, crop_index, role, rules, speaker, history, previous, offset,
                               *, analysis=None, publish_partial=None, capture_frame: Frame | None = None,
                               capture_origin: tuple[int, int] = (0, 0),
                               contextual_cache: OrderedDict | None = None):
        left, top = offset
        cap_ox, cap_oy = capture_origin
        height, width = tile.shape[:2]
        detections = models.detect_text(np.ascontiguousarray(tile))
        region_entries = _vision_text_regions_with_members(detections, role)
        regions = [region for region, _ in region_entries]
        script = self._game_script if (self._game_script is not None and self._game_script.entries) else None
        rec_hits: dict[int, tuple[str, str]] = {}
        if script is not None and region_entries:
            rec_fn = getattr(models, "recognize_boxes", None)
            if callable(rec_fn):
                flat_boxes: list[Box] = []
                slices: list[tuple[int, int]] = []
                for region, members in region_entries:
                    rboxes = members or [region]
                    start_idx = len(flat_boxes)
                    flat_boxes.extend(rboxes)
                    slices.append((start_idx, len(flat_boxes)))
                recognized = rec_fn(np.ascontiguousarray(tile), flat_boxes)
                if recognized is not None:
                    for idx, (start_idx, end_idx) in enumerate(slices):
                        ocr_text = "\n".join(
                            cleaned for t in recognized[start_idx:end_idx]
                            if (cleaned := strip_lone_surrogates(t)).strip()
                        )
                        if ocr_text:
                            hit = script.lookup(ocr_text)
                            if hit is not None:
                                rec_hits[idx] = (ocr_text, hit)

        recent: dict[str, str] = {}
        for line in previous:
            norm_prev = self._normalize(line.source, True) or line.source.strip()
            canon_prev = canonical_live_key(line.source) or norm_prev
            if norm_prev:
                recent[norm_prev] = line.translation
            if canon_prev:
                recent[canon_prev] = line.translation
        lines = []
        tokens = None
        supports_streaming = bool(getattr(models, "supports_streaming", False))
        for region_index, (region, members) in enumerate((*region_entries, (None, ()))):
            fallback = region is None
            if fallback and lines:
                break
            if analysis is not None:
                with self._state:
                    if not self._analysis_is_current(analysis):
                        return (), None
            if not fallback and region_index in rec_hits:
                source, translation = rec_hits[region_index]
                x1, y1, x2, y2 = region
                box = (left + x1, top + y1, left + x2, top + y2)
                if role == "dialogue" and translation.strip():
                    text = self._normalize(source, True) or source.strip()
                    canon = canonical_live_key(source) or text
                    turn = _DialogueTurn(crop_index, box, perf_counter(), (speaker, text, translation))
                    draft_index = self._continuing_turn(history, crop_index, box, speaker, text, recent)
                    if draft_index is not None:
                        history[draft_index] = turn
                    elif canon not in recent and text not in recent and not self._same_as_last_turn(history, turn):
                        history.append(turn)
                if translation.strip():
                    lines.append(TranslatedLine(box, source, translation))
                continue

            if fallback:
                if regions == [(0, 0, width, height)]:
                    break
                image = tile
                box = (0, max(0, height - 24), width, height)
            else:
                x1, y1, x2, y2 = region
                margin = max(2, min(12, (y2 - y1) // 5))
                image = tile[max(0, y1 - margin):y2 + margin, max(0, x1 - margin):x2 + margin]
                box = region
            out_box = (left + box[0], top + box[1], left + box[2], top + box[3])

            script_override: tuple[str, str] | None = None
            cache_override: tuple[str, str] | None = None
            vision_source = ""
            call_kwargs: dict[str, object] = {}
            if supports_streaming:
                def handle_partial(partial_text: str, *, _box=out_box, _fallback=fallback) -> None:
                    if (
                        script_override is not None
                        or cache_override is not None
                        or not isinstance(partial_text, str)
                        or not partial_text.strip()
                    ):
                        return
                    if publish_partial is not None:
                        partial_line = TranslatedLine(
                            _box, vision_source, partial_text, compact_background=_fallback,
                        )
                        publish_partial((*lines, partial_line), getattr(models, "last_token_count", None))

                def handle_vision_source(src: str) -> None:
                    nonlocal script_override, cache_override, vision_source
                    if not isinstance(src, str):
                        return
                    src = strip_lone_surrogates(src)
                    if not src.strip():
                        return
                    vision_source = src
                    if script_override is not None or cache_override is not None:
                        return
                    if script is not None:
                        hit = script.lookup(src)
                        if hit is not None:
                            script_override = (src, hit)
                            self._invoke_cancel(*self._capture_inflight(models))
                            return
                    if contextual_cache is not None and role == "dialogue":
                        canon_src = canonical_live_key(src) or self._normalize(src, True) or src.strip()
                        if canon_src and (len(canon_src) >= 6 or history.maxlen == 0):
                            cached_hit = read_cached_translation(
                                contextual_cache, contextual_cache_key(
                                    role, speaker, rules, src, (), tuple(turn.context for turn in history),
                                ),
                            )
                            if cached_hit is not None:
                                cache_override = (src, cached_hit)
                                self._invoke_cancel(*self._capture_inflight(models))

                call_kwargs = _supported_kwargs(
                    models.translate_image,
                    on_partial=handle_partial,
                    on_vision_source=handle_vision_source,
                )

            if not fallback and capture_frame is not None:
                member_out_boxes = [
                    (left + mx1 - cap_ox, top + my1 - cap_oy, left + mx2 - cap_ox, top + my2 - cap_oy)
                    for mx1, my1, mx2, my2 in (members or [region])
                ]
                sig = TextStrokeSignature.from_boxes(
                    capture_frame, member_out_boxes, check_interval=_STROKE_CHECK_INTERVAL,
                )
            else:
                sig = None
            try:
                with self._track_inflight(models, analysis, stroke_signature=sig):
                    source, translation = models.translate_image(
                        np.ascontiguousarray(image), role=role, rules=rules, speaker=speaker,
                        history=tuple(turn.context for turn in history),
                        **call_kwargs,
                    )
            except LiveRequestCancelled:
                override = script_override or cache_override
                if override is None:
                    raise
                if analysis is not None:
                    with self._state:
                        if not self._analysis_is_current(analysis):
                            raise
                source, translation = override
            source = strip_lone_surrogates(source)
            tokens = getattr(models, "last_token_count", None)
            matched_script = False
            if script is not None and source.strip():
                hit = script.lookup(source)
                if hit is not None:
                    translation = hit
                    matched_script = True
            if not matched_script and not assess_translation(source, translation).accepted:
                continue
            if (
                not matched_script
                and contextual_cache is not None
                and role == "dialogue"
                and source.strip()
                and source.strip() != "[Ảnh]"
            ):
                canon = canonical_live_key(source) or self._normalize(source, True) or source.strip()
                if canon and (len(canon) >= 6 or history.maxlen == 0):
                    ctx_key = contextual_cache_key(
                        role, speaker, rules, source, (), tuple(turn.context for turn in history),
                    )
                    cached = read_cached_translation(contextual_cache, ctx_key)
                    if cached is not None:
                        translation = cached
                    elif translation.strip():
                        with self._commit_result(analysis):
                            remember_translation(
                                contextual_cache, ctx_key, translation, max_size=_CONTEXTUAL_CACHE_SIZE,
                            )
            if not source.strip() or not translation.strip():
                continue
            if role == "dialogue":
                text = self._normalize(source, True) or source.strip()
                canon = canonical_live_key(source) or text
                turn = _DialogueTurn(crop_index, out_box, perf_counter(), (speaker, text, translation))
                draft_index = self._continuing_turn(history, crop_index, out_box, speaker, text, recent)
                with self._commit_result(analysis):
                    if draft_index is not None:
                        history[draft_index] = turn
                    elif canon not in recent and text not in recent and not self._same_as_last_turn(history, turn):
                        history.append(turn)
            lines.append(TranslatedLine(out_box, source, translation, compact_background=fallback))
        return tuple(lines), tokens

    @staticmethod
    def _same_as_last_turn(history, turn: _DialogueTurn) -> bool:
        if not history:
            return False
        last_speaker, last_text, last_translation = history[-1].context
        speaker, text, translation = turn.context
        return (
            last_speaker == speaker
            and last_translation == translation
            and (canonical_live_key(last_text) or last_text) == (canonical_live_key(text) or text)
        )

    @staticmethod
    def _continuing_turn(history, crop_index, box, speaker, text, recent):
        now = perf_counter()
        return next((
            index for index in reversed(range(len(history)))
            if history[index].continues(crop_index, box, speaker, text, recent, now)
        ), None)

    _normalize = staticmethod(normalize_live_text)

    def _translate_non_contextual(
        self,
        models: _Models,
        detected: list[tuple[Box, str]],
        cache: OrderedDict[str, str],
        *,
        preserve_line_breaks: bool = False,
        analysis: tuple[int, int | None] | None = None,
        publish_partial: Callable[[tuple[TranslatedLine, ...], int | None], None] | None = None,
        stroke_signature: TextStrokeSignature | None = None,
    ):
        detected = [(box, strip_lone_surrogates(source)) for box, source in detected]
        script = self._game_script if (self._game_script is not None and self._game_script.entries) else None
        track = (
            (lambda: self._track_inflight(models, analysis, stroke_signature=stroke_signature))
            if analysis is not None else None
        )
        if script is not None and not self._group_dialogue:
            script_lines: list[TranslatedLine] = []
            missed_detected: list[tuple[Box, str]] = []
            for group_box, group_source, members in _group_dialogue_lines_with_members(detected):
                hit = script.lookup(group_source)
                if hit is not None:
                    if hit.strip():
                        script_lines.append(TranslatedLine(group_box, group_source, hit))
                else:
                    missed_detected.extend(members)
            if not missed_detected:
                return tuple(sorted(script_lines, key=lambda line: (line.box[1], line.box[0]))), None

            def emit_combined(partial_lines: tuple[TranslatedLine, ...], tokens: int | None) -> None:
                if publish_partial is not None:
                    combined = tuple(
                        sorted((*script_lines, *partial_lines), key=lambda line: (line.box[1], line.box[0])),
                    )
                    publish_partial(combined, tokens)

            translated_lines, token_count = self._translate(
                models, missed_detected, cache,
                preserve_line_breaks=False,
                game_script=script,
                on_partial=emit_combined if publish_partial is not None else None,
                track_inflight=track,
                commit_result=lambda: self._commit_result(analysis),
            )
            combined = tuple(sorted((*script_lines, *translated_lines), key=lambda line: (line.box[1], line.box[0])))
            return combined, token_count

        return self._translate(
            models, detected, cache,
            preserve_line_breaks=preserve_line_breaks,
            game_script=script,
            on_partial=publish_partial,
            track_inflight=track,
            commit_result=lambda: self._commit_result(analysis),
        )

    @staticmethod
    def _translate(
        models: _Models,
        detected: list[tuple[Box, str]],
        cache: OrderedDict[str, str],
        *,
        preserve_line_breaks: bool = False,
        game_script: GameScript | None = None,
        on_partial: Callable[[tuple[TranslatedLine, ...], int | None], None] | None = None,
        track_inflight: Callable[[], AbstractContextManager[None]] | None = None,
        commit_result: Callable[[], AbstractContextManager[None]] | None = None,
    ):
        script = game_script if (game_script is not None and game_script.entries) else None
        entries: list[tuple[Box, str, str | None, str | None]] = []
        translations: dict[str, str] = {}
        missing: dict[str, str] = {}
        for box, source in detected:
            source = strip_lone_surrogates(source)
            text = LiveTranslationSession._normalize(source, preserve_line_breaks)
            script_hit = None
            if script is not None:
                script_hit = script.lookup(source)
                if script_hit is None and text:
                    script_hit = script.lookup(text)
            if script_hit is not None:
                entries.append((box, source, None, script_hit))
                continue
            if not text:
                continue
            cache_key = canonical_live_key(text) or text
            entries.append((box, source, cache_key, None))
            cached = read_cached_translation(cache, cache_key)
            if cached is None:
                missing.setdefault(cache_key, text)
            else:
                translations[cache_key] = cached

        token_count = None
        if missing:
            missing_keys = list(missing.keys())
            missing_texts = list(missing.values())
            call_kwargs: dict[str, object] = {}
            if on_partial is not None and getattr(models, "supports_streaming", False):
                partial_translations = dict(translations)

                def handle_partial(index: int, partial_text: str) -> None:
                    if not isinstance(partial_text, str) or not partial_text.strip():
                        return
                    if not (0 <= index < len(missing_keys)):
                        return
                    partial_translations[missing_keys[index]] = partial_text
                    partial_lines = tuple(
                        TranslatedLine(
                            box,
                            source,
                            fixed if fixed is not None else partial_translations[key],
                        )
                        for box, source, key, fixed in entries
                        if (fixed is not None and fixed.strip())
                        or (key is not None and key in partial_translations and partial_translations[key].strip())
                    )
                    if partial_lines:
                        on_partial(partial_lines, getattr(models, "last_token_count", None))

                call_kwargs = _supported_kwargs(models.translate, on_partial=handle_partial)

            inflight_ctx = track_inflight() if track_inflight is not None else nullcontext()
            with inflight_ctx:
                results = models.translate(missing_texts, **call_kwargs)
            token_count = getattr(models, 'last_token_count', None)
            with commit_result() if commit_result is not None else nullcontext():
                for cache_key, translation in zip(missing_keys, results, strict=True):
                    if assess_translation(missing[cache_key], translation).accepted:
                        translations[cache_key] = translation
                        remember_translation(cache, cache_key, translation)
                    else:
                        translations[cache_key] = ""

        lines = tuple(
            TranslatedLine(box, source, fixed if fixed is not None else translations[key])
            for box, source, key, fixed in entries
            if (fixed if fixed is not None else translations[key]).strip()
        )
        return lines, token_count

    @staticmethod
    def _close_models(models: _Models) -> None:
        try:
            models.close()
        except Exception:
            _LOG.exception('Error closing live translation models')
