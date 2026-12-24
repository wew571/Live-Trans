"""Read and translate text streams from a selected Windows game."""

import json
import logging
import os
import re
import subprocess
import sys
from collections import OrderedDict, deque
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait as wait_futures
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import lru_cache, partial
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition, Event, Lock, Thread
from time import monotonic, perf_counter

import numpy as np
from pywintypes import error as Win32Error

from core.config import config_dir
from core.game.live_game_script import GameScript
from core.live.live_hook_events import normalize_hook_event
from core.live.live_hook_trace import HookTrace
from core.live.live_hook_widgets import HookWidgets, WidgetVersion
from core.live.live_hook_turns import HookTurn, HookTurnAssembler, add_to_burst, is_widget_redraw
from core.hook.auto_hook_store import (
    MAX_AUTO_HOOKS,
    SavedHookConfig,
    compute_pe_fingerprint,
    is_valid_auto_hook_spec,
    legacy_stream_config_path,
    load_game_hook_config,
    load_hook_config,
    save_hook_config,
    stream_config_path,
)
from core.translation.choice_batch import can_batch_choices
from core.translation.live_models import (
    _validate_recognition_boxes,
    LiveRequestCancelled,
    RecoverableLiveModelError,
    cancel_inflight_request,
    capture_inflight_request,
)
from core.live import live_perf
from core.live.live_text_processing import (
    canonical_live_key,
    normalize_live_text,
    read_cached_translation,
    remember_translation,
    strip_lone_surrogates,
)
from core.live.live_translation import (
    Box,
    _group_dialogue_lines_with_members,
    _join_line_fragments_with_members,
    _supported_kwargs,
    _vision_text_regions,
)
from core.settings.ocr_settings import normalize_qwen_temperature, valid_history_turns
from core.translation.quality import assess_translation, contextual_cache_key
from core.window_capture import list_windows, open_window_capture
from core.window_capture import window_executable as _window_executable


_ATRI_EXE = "atri-mydearmoments-.exe"
_JAPANESE = re.compile(r"[\u3041-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
_ATRI_LINE_BREAK = re.compile(r"[ \t]*(?:\\r\\n|\\n|\\?[\r\n]+)[ \t]*")
_ATRI_REPEATED_QUOTE = re.compile(r"(「[^「」]+」)(?:\1)+")
_ATRI_SENTENCE_BREAK = re.compile(r"(?<=[。！？])(?=[^」』])")
_ATRI_UI_MENU_TOKEN_RE = re.compile(
    r"^(?:SAVE|LOAD|AUTO|SKIP|LOG|BACK|CONFIG|SYSTEM|TITLE|Q\.SAVE|Q\.LOAD|START|EXIT|\d+)$",
    re.IGNORECASE,
)
_LEADING_ELLIPSIS_RE = re.compile(
    r"^([\s\u3000]*[「『（(“\"'«]?[\s\u3000]*)(?:[.…‥・⋯]{2,}|ー{2,})[\s\u3000]*"
)
_OPENING_QUOTE_PREFIX_RE = re.compile(r'^([\s\u3000]*["“«\'「『（(][\s\u3000]*)(.*)$', re.DOTALL)
_KANA = re.compile(r"[\u3041-\u309f\u30a1-\u30fa]")
_SIMPLIFIED_CHINESE = re.compile(r"[这们说还无时复觉书语发见对岁进过边为从]")
_MAX_STREAMS = 128
_MAX_PREVIEW_LENGTH = 240
_CAPTURE_POLL_TIMEOUT_SECONDS = 0.08
_CAPTURE_POLL_STEP_SECONDS = 0.015
_MAX_CAPTURE_POLLS = 6
_DETECTOR_COOLDOWN_SECONDS = 2.0
_MAX_DETECTOR_ERRORS = 3
_SPEAKER_PAIR_WINDOW_SECONDS = 0.60
_LATE_SPEAKER_CATCHUP_SECONDS = 0.08
_MAX_SPEAKER_LENGTH = 40
_MAX_OCR_DISCOVERY_SAMPLES = 3
_MIN_OCR_SAMPLE_CHARS = 4
_MAX_BURST_ITEMS = 4
_MAX_CHOICE_ITEMS = 32
_BURST_GATHER_SECONDS = 0.045
_BURST_EXTEND_STEP_SECONDS = 0.030
_BURST_MAX_WINDOW_SECONDS = 0.110
_WIDGET_REDRAW_WINDOW_SECONDS = 2.0
_CROSS_SLOT_DEDUP_SECONDS = 1.50
_STALE_SLOT_AGE_SECONDS = 0.15
_TYPEWRITER_RELOCATE_DELAY_SECONDS = 0.26
_LOCATE_PRIORITY_WAIT_SECONDS = 0.12
_TYPEWRITER_PARTIAL_OCR_RATIO = 0.72
_ANCHOR_MIN_DET_SCORE = 0.45
_ANCHOR_MIN_SIMILARITY = 0.42
_MAX_ANCHOR_CANDIDATES = 12
_ANCHOR_PIXEL_BUDGET = 8 * 1024 * 1024
_KEEP = object()
_LOG = logging.getLogger(__name__)
_SHUTDOWNS_LOCK = Lock()
_HELPER_SHUTDOWNS: dict[int, set[Event]] = {}


class HookError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _game_path(root: Path) -> Path:
    return config_dir(root) / "text-hook" / "game.txt"


def _legacy_game_path(root: Path) -> Path:
    return root / "models/text-hook/game.txt"


def load_game_path(root: Path) -> Path | None:
    path = _game_path(root)
    if not path.is_file():
        legacy = _legacy_game_path(root)
        if legacy.is_file():
            path = legacy
    try:
        value = path.read_text(encoding="utf-8").strip()
        return Path(value) if value else None
    except (OSError, UnicodeError, ValueError):
        return None


def save_game_path(root: Path, path: Path) -> None:
    _write_setting(_game_path(root), str(path))


def _write_setting(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
            pending = Path(temporary.name)
            temporary.write(value)
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def _stream_setting(root: Path, game: Path) -> Path:
    return stream_config_path(root, game)


def _legacy_stream_setting(root: Path, game: Path) -> Path:
    return legacy_stream_config_path(root, game)


def _load_stream_setting(path: Path) -> str | None:
    cfg = load_hook_config(path)
    return cfg.dialogue_stream if cfg is not None else None


def supports_text_hook(path: Path) -> bool:
    return path.suffix.casefold() == ".exe" and path.is_file()


def _is_atri(path: Path) -> bool:
    return path.name.casefold() == _ATRI_EXE and (path.parent / "data.xp3").is_file()


def find_game_window(path: Path):
    path = path.resolve()
    if not supports_text_hook(path):
        raise HookError("unsupported", path.name)
    for window in list_windows(os.getpid()):
        executable = _window_executable(window.pid)
        if executable is not None and executable.resolve() == path:
            return window
    raise HookError("not_running", "Open the selected game and press Start again.")


def _clean_unquoted_sentences(text):
    if text.startswith(("「", "『")) or '"' in text:
        return text
    runs = [(sentence, sum(1 for _ in copies))
            for sentence, copies in groupby(part.strip() for part in _ATRI_SENTENCE_BREAK.split(text))]
    if not any(count > 1 for _, count in runs):
        return text
    japanese_end = max((i + 1 for i, (sentence, _) in enumerate(runs) if _KANA.search(sentence)), default=0)
    variants = runs[japanese_end:]
    # ATRI may emit its unquoted Simplified/Traditional variants after repeated Japanese.
    # Kana-free Japanese by itself is insufficient evidence to trim a suffix.
    if (japanese_end and variants and any(count > 1 for _, count in runs[:japanese_end])
            and all(count > 1 for _, count in variants) and _SIMPLIFIED_CHINESE.search(variants[0][0])):
        runs = runs[:japanese_end]
    return "".join(sentence for sentence, _ in runs)


class AtriDialogue:
    def __init__(self, pid):
        self._pid = pid
        self.clear()

    def read(self, event, *, speaker: str | None = None):
        if event.get("pid") != self._pid or event.get("hook") not in ("EmbedKrkrZ", "Kirikiri"):
            return None
        raw = event.get("text")
        if not isinstance(raw, str):
            return None
        original = raw.strip()
        if _JAPANESE.search(raw):
            # The same ATRI line can arrive with layout breaks in only some copies.
            flattened = _ATRI_LINE_BREAK.sub("", raw).strip()
            text = flattened
            # ATRI batches repeated Japanese dialogue followed by quoted language variants.
            prefix, quote, variants = text.partition('"')
            if quote and variants.endswith('"') and _JAPANESE.search(prefix):
                repeat = (prefix + prefix).find(prefix, 1)
                if 0 < repeat < len(prefix):
                    text = prefix[:repeat]
            else:
                repeat = (text + text).find(text, 1)
                if 1 < repeat < len(text) and not (
                    repeat == 2
                    and len(text) == 4
                    and _KANA.fullmatch(text[0])
                    and _KANA.fullmatch(text[1])
                ):
                    text = text[:repeat]
            text = _ATRI_REPEATED_QUOTE.sub(r"\1", text)
            text = _clean_unquoted_sentences(text)
            if not _JAPANESE.search(text):
                return None
        else:
            flattened = re.sub(r"\s+", " ", _ATRI_LINE_BREAK.sub(" ", raw)).strip()
            text = flattened
            repeat = (text + text).find(text, 1)
            if 1 < repeat < len(text):
                text = text[:repeat].strip()
            if not _has_alnum_content(text) or _ATRI_UI_MENU_TOKEN_RE.fullmatch(text) is not None:
                return None
        resolved_speaker = _event_speaker(event) if speaker is None else speaker
        prev_key = (resolved_speaker, text)
        if prev_key == self._previous:
            return None
        self._previous = prev_key
        return original if text == flattened else text

    def clear(self):
        self._previous = None

    def update_speaker(self, speaker: str) -> None:
        if self._previous is not None:
            self._previous = (speaker, self._previous[1])


def dialogue_box(detections, width, height):
    """Find a dialogue block in ATRI's lower subtitle area."""
    lower = [
        (box, score) for box, score in detections
        if score >= 0.5 and height * 0.58 <= box[1] <= height * 0.90
        and box[2] - box[0] >= width * 0.035
    ]
    blocks = [
        box for box in _vision_text_regions(lower, "dialogue")
        if box[2] - box[0] >= width * 0.08 and box[3] - box[1] <= height * 0.23
    ]
    return max(blocks, key=lambda box: (box[2] - box[0], box[3] - box[1]), default=None)


def _event_speaker(event) -> str:
    raw = event.get("speaker")
    if isinstance(raw, str) and raw.strip():
        return normalize_live_text(raw, False, minimum_alnum=1)
    return ""


def _is_fallback_stream_id(stream_id: str | None) -> bool:
    return isinstance(stream_id, str) and stream_id.startswith(("krkr:glyph|", "gdi:", "font:"))


def _has_alnum_content(value: str) -> bool:
    return isinstance(value, str) and any(ch.isalnum() for ch in value)


def _strip_leading_ellipsis(source: str) -> str:
    return _LEADING_ELLIPSIS_RE.sub(r"\1", source, count=1)


def _prepend_ellipsis_to_translation(translated: str) -> str:
    stripped = translated.strip()
    if not stripped:
        return translated
    match = _OPENING_QUOTE_PREFIX_RE.match(stripped)
    if match is not None:
        open_q, rest = match.group(1), match.group(2)
        if rest.startswith(("...", "…", "‥")):
            return stripped
        return f"{open_q}...{rest}"
    if stripped.startswith(("...", "…", "‥")):
        return stripped
    return f"...{stripped}"


def _extract_ocr_discovery_samples(ocr_items) -> list[str]:
    if not ocr_items:
        return []
    candidates: list[tuple[float, int, int, str]] = []
    seen: set[str] = set()
    for index, item in enumerate(ocr_items):
        text: str | None = None
        score = 1.0
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            raw_text = item.get("text")
            if isinstance(raw_text, str):
                text = raw_text
            raw_score = item.get("score")
            if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
                score = float(raw_score)
        elif isinstance(item, (tuple, list)):
            if len(item) >= 3 and isinstance(item[1], str):
                text = item[1]
                if isinstance(item[2], (int, float)) and not isinstance(item[2], bool):
                    score = float(item[2])
            elif len(item) == 2:
                first, second = item
                if isinstance(second, str):
                    text = second
                elif isinstance(first, str):
                    text = first
                    if isinstance(second, (int, float)) and not isinstance(second, bool):
                        score = float(second)
            elif len(item) == 1 and isinstance(item[0], str):
                text = item[0]
        if not isinstance(text, str):
            continue
        cleaned = normalize_live_text(text, False, minimum_alnum=1)
        if not cleaned or cleaned in seen:
            continue
        non_space_len = sum(not ch.isspace() for ch in cleaned)
        if non_space_len < _MIN_OCR_SAMPLE_CHARS:
            continue
        seen.add(cleaned)
        candidates.append((score, non_space_len, -index, cleaned))
    candidates.sort(key=lambda entry: (entry[0], entry[1], entry[2]), reverse=True)
    return [entry[3] for entry in candidates[:_MAX_OCR_DISCOVERY_SAMPLES]]


@dataclass(frozen=True)
class HookStream:
    id: str
    label: str
    preview: str


@dataclass(frozen=True)
class HookSubtitle:
    source: str
    translation: str
    size: tuple[int, int] | None = None
    box: Box | None = None
    is_partial: bool = False
    extra: tuple["HookSubtitle", ...] = ()
    layout_only: bool = False


@dataclass(frozen=True, eq=False)
class _AnchorBatch:
    scope: object
    shape: tuple[int, ...]
    boxes: list[list[int]]
    pixels: tuple[np.ndarray, ...]
    lines: tuple[str, ...]

    @staticmethod
    def regions(frame, flat_boxes):
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3
                or frame.shape[2] != 3 or frame.dtype != np.uint8):
            return [], ()
        boxes = _validate_recognition_boxes(flat_boxes, frame.shape[1], frame.shape[0])
        if sum((r - x) * (b - y) * 3 for x, y, r, b in boxes) > _ANCHOR_PIXEL_BUDGET:
            return [], ()
        return boxes, tuple(frame[y:b, x:r] for x, y, r, b in boxes)

    def matches(self, scope, frame, boxes, crops):
        if self.scope != scope or self.shape != frame.shape or self.boxes != boxes:
            return False
        try:
            return all(np.array_equal(old, new) for old, new in zip(self.pixels, crops, strict=True))
        except MemoryError:
            return False


@dataclass(frozen=True)
class _CandidateBlock:
    box: Box
    member_boxes: tuple[Box, ...]
    rows: tuple[tuple[Box, tuple[Box, ...]], ...] = ()


@dataclass(frozen=True)
class _LocateOutcome:
    size: tuple[int, int] | None
    boxes: tuple[Box | None, ...]
    ocr_texts: tuple[str, ...]
    rec_used: bool
    frame_captured: bool
    is_legacy_atri: bool = False


@dataclass(frozen=True)
class _ActiveSlotItem:
    source: str
    speaker: str
    translation: str
    canon_key: str
    size: tuple[int, int] | None = None
    box: Box | None = None
    matched_ocr: str = ""
    role: str = "unknown"
    turn_id: str = ""
    sources: tuple[WidgetVersion, ...] = ()
    completeness: str = "legacy"
    speaker_evidence: str = ""
    cache_key: object = None

    def as_turn(self) -> HookTurn:
        return HookTurn(self.source, self.speaker, self.role, self.turn_id, self.sources,
                        completeness=self.completeness, speaker_evidence=self.speaker_evidence)


@dataclass
class _SlotState:
    assembler: HookTurnAssembler = field(default_factory=HookTurnAssembler)
    display_widgets: set[tuple[str, str]] = field(default_factory=set)
    display_choice_groups: set[str] = field(default_factory=set)
    pending_items: list[HookTurn] = field(default_factory=list)
    active_items: list[_ActiveSlotItem] = field(default_factory=list)
    pending_relocate_items: list[_ActiveSlotItem] = field(default_factory=list)
    relocated_sources: set[tuple[WidgetVersion, ...]] = field(default_factory=set)
    last_single: HookTurn | None = None
    shadow_active_hit: tuple[HookTurn, float] | None = None
    dirty: bool = False
    gathering: bool = False
    gather_started_at: float = 0.0
    gather_deadline: float = 0.0
    last_queued_pc: float = 0.0
    updated_at_pc: float = 0.0

    def clear(self) -> None:
        self.assembler.clear()
        self.display_widgets.clear()
        self.display_choice_groups.clear()
        self.pending_items.clear()
        self.active_items.clear()
        self.pending_relocate_items.clear()
        self.relocated_sources.clear()
        self.last_single = None
        self.shadow_active_hit = None
        self.dirty = False
        self.gathering = False
        self.gather_started_at = 0.0
        self.gather_deadline = 0.0
        self.last_queued_pc = 0.0
        self.updated_at_pc = 0.0


@dataclass
class _PendingTranslateTask:
    turn: HookTurn
    slot_index: int
    history: tuple[tuple[str, str, str], ...]
    cache_key: object
    from_script: bool
    cache_hit: bool
    translated: str | None
    record_history: bool = False
    retrying: bool = False
    redraw_of: _ActiveSlotItem | None = None
    deferred_unlocated: bool = False


@dataclass(frozen=True)
class _HookDecision:
    publish: bool = False
    cache: bool = False
    history: bool = False


def _decide_hook_result(task, *, current, single_context):
    turn, output = task.turn, task.translated
    if not current or turn.completeness not in ("full", "legacy") or turn.role == "speaker":
        return _HookDecision()
    if not isinstance(output, str) or not output.strip():
        return _HookDecision()
    if not task.from_script and not assess_translation(turn.text, output).accepted:
        return _HookDecision()
    substantive = _has_alnum_content(output)
    return _HookDecision(
        publish=True,
        cache=not task.from_script and not task.cache_hit and (
            substantive or sum(ch.isalnum() for ch in _strip_leading_ellipsis(turn.text)) < 2
        ),
        history=single_context and task.slot_index == 0 and turn.role != "choice"
        and (task.from_script or substantive),
    )


def _normalize_anchor_text(text: str) -> str:
    return "".join(ch.lower() for ch in strip_lone_surrogates(text) if ch.isalnum())


def _is_partial_typewriter_ocr(source: str, matched_ocr: str) -> bool:
    norm_src = _normalize_anchor_text(source)
    norm_ocr = _normalize_anchor_text(matched_ocr)
    if not norm_src or not norm_ocr:
        return False
    if len(norm_ocr) < _TYPEWRITER_PARTIAL_OCR_RATIO * len(norm_src):
        return True
    if len(norm_ocr) < len(norm_src):
        if len(norm_src) - len(norm_ocr) >= 2 and (
            norm_src.startswith(norm_ocr)
            or SequenceMatcher(None, norm_src[:len(norm_ocr)], norm_ocr).ratio() >= 0.88
        ):
            tail = norm_src[len(norm_ocr):]
            if not norm_ocr.endswith(tail):
                return True
        lines = [ln for ln in source.splitlines() if _normalize_anchor_text(ln)]
        if len(lines) >= 2:
            last_norm = _normalize_anchor_text(lines[-1])
            if last_norm and not norm_ocr.endswith(last_norm):
                head_norm = "".join(_normalize_anchor_text(ln) for ln in lines[:-1])
                if head_norm and SequenceMatcher(None, head_norm, norm_ocr).ratio() >= 0.82:
                    return True
    return False


def _anchor_text_similarity(source_text: str, block_text: str, *, normalize=_normalize_anchor_text) -> float:
    norm_src = normalize(source_text)
    norm_ocr = normalize(block_text)
    if not norm_src or not norm_ocr:
        return 0.0
    if norm_src == norm_ocr:
        return 1.0
    seq_ratio = SequenceMatcher(None, norm_src, norm_ocr).ratio()
    prefix_score = 0.0
    if len(norm_ocr) >= 4 and len(norm_src) > len(norm_ocr):
        head_len = min(len(norm_src), len(norm_ocr) + 4)
        if (
            norm_src.startswith(norm_ocr)
            or norm_ocr in norm_src
            or SequenceMatcher(None, norm_src[:head_len], norm_ocr).ratio() >= 0.78
        ):
            prefix_score = 0.55 + 0.40 * min(1.0, len(norm_ocr) / len(norm_src))
    elif len(norm_src) >= 6 and len(norm_ocr) > len(norm_src) and norm_src in norm_ocr:
        prefix_score = 0.55 + 0.40 * min(1.0, len(norm_src) / len(norm_ocr))
    return max(seq_ratio, prefix_score)


class _AnchorMatcher:
    """Session-local scores only. Never use visual similarity for translation reuse."""

    def __init__(self):
        self._normalize = lru_cache(maxsize=128)(_normalize_anchor_text)
        self._score = lru_cache(maxsize=256)(
            partial(_anchor_text_similarity, normalize=self._normalize)
        )

    def score(self, source: str, block: str) -> float:
        # The prefix rule is directional. Keep both raw strings in order.
        if len(source) > 512 or len(block) > 512:
            return _anchor_text_similarity(source, block)
        return self._score(source, block)


def _build_combined_subtitle(
    items: list[_ActiveSlotItem] | tuple[_ActiveSlotItem, ...],
    *,
    is_partial: bool = False,
) -> HookSubtitle | None:
    if not items:
        return None
    head = items[0]
    extra = tuple(
        HookSubtitle(
            it.source,
            it.translation,
            it.size,
            it.box,
            is_partial=False,
        )
        for it in items[1:]
    )
    return HookSubtitle(
        head.source,
        head.translation,
        head.size,
        head.box,
        is_partial=is_partial,
        extra=extra,
    )


class LiveTextHookSession:
    """Translate hook text and optionally locate the original dialogue on screen."""

    def __init__(self, root, target, models_factory, *, detector_factory=None, detector_size="small",
                 game_path=None, contextual=False, history_turns=2, rules="",
                 game_script: GameScript | None = None, ocr_probe_factory=None,
                 dual_streams: bool = False):
        if not valid_history_turns(history_turns):
            raise ValueError("Invalid live translation history length.")
        self._root = root
        self._target = target
        self._game_path = Path(game_path).resolve() if game_path is not None else None
        self._game_exe: Path | None = self._game_path
        self._models_factory = models_factory
        self._detector_factory = detector_factory
        self._detector_size = detector_size
        self._ocr_probe_factory = ocr_probe_factory
        self._dual_streams = bool(dual_streams)
        self._condition = Condition()
        self._dialogue = None
        self._stream_path = None
        self._saved_stream = None
        self._selected_stream = None
        self._saved_secondary_stream: str | None = None
        self._selected_secondary_stream: str | None = None
        self._saved_speaker_stream: str | None = None
        self._selected_speaker_stream: str | None = None
        self._saved_auto_hooks: tuple[str, ...] = ()
        self._paired_speaker_text: str = ""
        self._paired_speaker_at: float = 0.0
        self._last_dialogue_queued_at: float = 0.0
        self._manual_stream_selected = False
        self._primary_disabled = False
        self._stream_events = OrderedDict()
        self._streams = {}
        self._stream_priorities: dict[str, int] = {}
        self._stream_order: dict[str, int] = {}
        self._next_stream_order = 0
        self._previous = None
        self._previous_speaker: str = ""
        self._slots = (_SlotState(), _SlotState())
        self._active_locate_targets: tuple[str, ...] = ()
        self._cache = OrderedDict()
        self._contextual = contextual
        self._rules = rules
        self._game_script = game_script
        self._qwen_temperature: float | None = None
        self._history = deque(maxlen=history_turns)
        self._helper = None
        self._helper_stdin_lock = Lock()
        self._discovering_ocr = False
        self._hook_notices: deque[tuple[str, str]] = deque(maxlen=16)
        self._models = None
        self._inflight_models = None
        self._inflight_tasks = ()
        self._inflight_active_task: _PendingTranslateTask | None = None
        self._detector = None
        self._detector_errors = 0
        self._detector_retry_at = 0.0
        self._anchor_rec = None
        self._anchor_batch: _AnchorBatch | None = None
        self._anchor_matcher: _AnchorMatcher | None = None
        self._capture_generation = 0
        self._anchor_rec_errors = 0
        self._anchor_rec_retry_at = 0.0
        self._anchor_rec_disabled = False
        self._capture_stack = None
        self._capture = None
        self._last_capture_frame = None
        self._last_detection = None
        self._last_box = None
        self._locate_executor = None
        self._preload_models = False
        self._pending = self._result = self._error = None
        self._pending_speaker: str = ""
        self._closed = False
        self._stop = Event()
        self._widgets = HookWidgets()
        self._trace = HookTrace()
        self._layout_revision = 0
        self._revision = 0
        self._published_revision = None
        self.token_count = 0
        self.tokens_per_second: float | None = None
        self.latency_ms: float | None = None

    def start(self):
        Thread(target=self._read, name="text-hook-reader", daemon=True).start()
        Thread(target=self._translate, name="text-hook-translation", daemon=True).start()

    def _read(self):
        try:
            if not self._wait_for_previous_helper():
                return
            executable = _window_executable(self._target.pid)
            if executable is None:
                raise RuntimeError("The selected game process has exited.")
            game = executable.resolve()
            if not supports_text_hook(game) or (self._game_path is not None and game != self._game_path):
                raise RuntimeError("The process no longer matches the selected game executable.")
            stream_path = _stream_setting(self._root, game)
            saved_config = load_game_hook_config(self._root, game)
            with self._condition:
                if self._closed:
                    return
                self._game_exe = game
                self._stream_path = stream_path
                self._saved_stream = saved_config.dialogue_stream
                self._saved_secondary_stream = saved_config.secondary_dialogue_stream
                self._saved_speaker_stream = saved_config.speaker_stream
                self._saved_auto_hooks = saved_config.auto_hooks
                if saved_config.speaker_stream == "":
                    self._selected_speaker_stream = ""
                if _is_atri(game):
                    self._dialogue = AtriDialogue(self._target.pid)
                if (
                    self._saved_stream is not None
                    or (self._dual_streams and self._saved_secondary_stream is not None)
                    or self._dialogue is not None
                ) and not self._has_script_entries():
                    self._preload_models = True
                    self._condition.notify_all()
                worker = self._root / "core/hook/worker.py"
                self._helper = helper = subprocess.Popen(
                    [sys.executable, "-I", str(worker), str(self._root),
                     str(self._target.pid), str(game)],
                    cwd=self._root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW,
                )
            with closing(helper.stdout) as output:
                for line in output:
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ValueError("Invalid Text Hook response.")
                    if event.get("error"):
                        raise RuntimeError(event["error"])
                    if isinstance(event.get("status"), str) and "text" not in event:
                        if event.get("pid") not in (None, self._target.pid):
                            continue
                        inflight = (None, None)
                        with self._condition:
                            if self._closed:
                                return
                            status_code = event["status"]
                            msg = str(event.get("message") or "").strip()
                            auto_hook = event.get("auto_hook")
                            if (
                                status_code == "discovered"
                                and isinstance(auto_hook, str)
                                and is_valid_auto_hook_spec(auto_hook)
                            ):
                                if auto_hook in self._saved_auto_hooks:
                                    next_hooks = self._saved_auto_hooks[:MAX_AUTO_HOOKS]
                                else:
                                    next_hooks = (*self._saved_auto_hooks, auto_hook)[-MAX_AUTO_HOOKS:]
                                self._saved_auto_hooks = next_hooks
                                secondary_collided = (
                                    self._selected_secondary_stream == auto_hook
                                    or self._saved_secondary_stream == auto_hook
                                )
                                if self._selected_secondary_stream == auto_hook:
                                    self._selected_secondary_stream = None
                                    self._slots[1].clear()
                                next_secondary = (
                                    None
                                    if self._saved_secondary_stream == auto_hook
                                    else self._saved_secondary_stream
                                )
                                speaker_collided = (
                                    self._selected_speaker_stream == auto_hook
                                    or self._saved_speaker_stream == auto_hook
                                )
                                if self._selected_speaker_stream == auto_hook:
                                    self._selected_speaker_stream = None
                                    self._paired_speaker_text = ""
                                    self._paired_speaker_at = 0.0
                                next_speaker = (
                                    None
                                    if self._saved_speaker_stream == auto_hook
                                    else self._saved_speaker_stream
                                )
                                with suppress(OSError):
                                    self._save_stream_config_locked(
                                        dialogue_stream=auto_hook,
                                        secondary_stream=next_secondary,
                                        speaker_stream=next_speaker,
                                        auto_hooks=next_hooks,
                                    )
                                self._saved_stream = auto_hook
                                self._saved_secondary_stream = next_secondary
                                self._saved_speaker_stream = next_speaker
                                self._manual_stream_selected = False
                                self._primary_disabled = False
                                if self._selected_stream != auto_hook:
                                    if auto_hook in self._streams:
                                        self._selected_stream = auto_hook
                                        self._clear_slot0_and_context_locked()
                                        if auto_hook in self._stream_events:
                                            self._queue_event(
                                                self._stream_events[auto_hook],
                                                record_dialogue_time=True,
                                            )
                                    else:
                                        self._selected_stream = None
                                        self._clear_slot0_and_context_locked()
                                    inflight = self._capture_inflight(self._inflight_models)
                                elif speaker_collided or secondary_collided:
                                    self._clear_slot0_and_context_locked()
                                    if auto_hook in self._stream_events:
                                        self._queue_event(
                                            self._stream_events[auto_hook],
                                            record_dialogue_time=True,
                                        )
                                    inflight = self._capture_inflight(self._inflight_models)
                            if msg:
                                self._hook_notices.append((status_code, msg))
                        self._invoke_cancel(*inflight)
                        continue
                    inflight = (None, None)
                    with self._condition:
                        if self._closed:
                            return
                        if self._read_event(event):
                            inflight = self._capture_inflight(self._inflight_models)
                    self._invoke_cancel(*inflight)
            raise RuntimeError("Text Hook disconnected from the selected game.")
        except (OSError, RuntimeError, ValueError) as error:
            self._fail(error)

    def _refresh_widget_layout(self):
        """Wake the UI even when the last box was removed and poll() returns None."""
        self._layout_revision += 1
        combined = _build_combined_subtitle([it for slot in self._slots for it in slot.active_items])
        self._result = replace(combined, layout_only=True) if combined else None
        self._condition.notify_all()

    def _task_current(self, task):
        # Called under the session lock. A late speaker can replace a pending
        # task without changing the source text or its widget sequence.
        return self._widgets.current(task.turn.sources) and any(
            turn is task.turn for turn in self._slots[task.slot_index].pending_items
        )

    def _can_retry(self, revision, task):
        with self._condition:
            return not self._closed and revision == self._revision and self._task_current(task)

    def _cancel_obsolete_batch(self):
        if not self._inflight_tasks:
            return False
        if self._inflight_active_task is not None and not self._task_current(self._inflight_active_task):
            return True
        return not any(self._task_current(task) for task in self._inflight_tasks)

    def _retire_widget_sources(self):
        current = self._widgets.current
        changed = False
        for index, slot in enumerate(self._slots):
            slot.assembler.discard_stale(current)
            before = len(slot.active_items), len(slot.pending_items)
            slot.active_items = [it for it in slot.active_items if current(it.sources)]
            slot.pending_items = [it for it in slot.pending_items if current(it.sources)]
            slot.pending_relocate_items = [it for it in slot.pending_relocate_items if current(it.sources)]
            if before != (len(slot.active_items), len(slot.pending_items)):
                changed = True
                if not slot.pending_items:
                    slot.dirty = slot.gathering = False
            if slot.last_single and not current(slot.last_single.sources):
                slot.last_single = None
                if index == 0:
                    self._previous = self._pending = None
                    self._previous_speaker = self._pending_speaker = ""
                    self._published_revision = None
            if slot.shadow_active_hit and not current(slot.shadow_active_hit[0].sources):
                slot.shadow_active_hit = None
        for key, saved in self._stream_events.items():
            if not current(saved.get("_sources", ())):
                if key == self._selected_speaker_stream:
                    self._paired_speaker_text = ""
                    self._paired_speaker_at = 0.0
                replay = {"pid": self._target.pid, "stream": key, "text": ""}
                for slot in self._slots:
                    turns = [it.as_turn() for it in slot.active_items] + slot.pending_items
                    last = next((t for t in reversed(turns) if t.sources and t.sources[0].stream == key), None)
                    if last:
                        replay.update(text=last.text, speaker=last.speaker, _sources=last.sources,
                                      turn={"id": last.turn_id, "role": last.role, "completeness": last.completeness})
                        break
                self._stream_events[key] = replay
                self._streams[key] = replace(self._streams[key], preview=replay["text"][:_MAX_PREVIEW_LENGTH])
        if changed:
            self._refresh_widget_layout()

    def hook_diagnostics(self):
        return self._trace.snapshot()

    def _active_widget_keys_locked(self) -> set[tuple[str, str]]:
        keys: set[tuple[str, str]] = set()
        for slot in self._slots:
            for item in slot.active_items:
                for src in item.sources:
                    keys.add((src.stream, src.object_id))
            for item in slot.pending_relocate_items:
                for src in item.sources:
                    keys.add((src.stream, src.object_id))
            for turn in slot.pending_items:
                for src in turn.sources:
                    keys.add((src.stream, src.object_id))
            for src in slot.assembler.live_sources():
                keys.add((src.stream, src.object_id))
        for task in self._inflight_tasks:
            for src in task.turn.sources:
                keys.add((src.stream, src.object_id))
        return keys

    def _protected_widget_keys_locked(self) -> set[tuple[str, str]]:
        keys = self._active_widget_keys_locked()
        for slot in self._slots:
            if slot.last_single is not None:
                for src in slot.last_single.sources:
                    keys.add((src.stream, src.object_id))
            if slot.shadow_active_hit is not None:
                for src in slot.shadow_active_hit[0].sources:
                    keys.add((src.stream, src.object_id))
        return keys

    def _read_event(self, event):
        if self._closed:
            return False
        event = normalize_hook_event(event, self._target.pid)
        if event is None:
            self._trace.record("invalid_event")
            return False
        stream = event["stream"]
        self._trace.record("received", stream)
        source = event.get("source")
        if source:
            preferred = {
                s for s in (self._selected_stream, self._selected_secondary_stream, self._selected_speaker_stream)
                if isinstance(s, str) and s
            }
            version = self._widgets.accept(
                stream,
                event,
                source,
                protected=self._protected_widget_keys_locked(),
                preferred_streams=preferred,
                active_keys=self._active_widget_keys_locked(),
            )
            if version is None:
                self._trace.record("ignored_widget", stream)
                return False
            self._retire_widget_sources()
            if source["op"] == "clear":
                self._trace.record("cleared", stream)
                return self._cancel_obsolete_batch()
            event = dict(event, _sources=(version,))
        queued = self._read_text_event(event)
        return queued or (source is not None and self._cancel_obsolete_batch())

    def _read_text_event(self, event):
        raw = event.get("text")
        stream_id = event.get("stream", event.get("hook"))
        if not isinstance(raw, str):
            return False
        meta = event.get("turn")
        if isinstance(meta, dict) and meta.get("partial") is True:
            self._trace.record("partial_source", stream_id)
            # Never promote a partial to a preview that can be replayed on selection.
            if stream_id == self._selected_stream:
                self._slots[0].assembler.discard(meta.get("id"))
            elif stream_id == self._selected_secondary_stream:
                self._slots[1].assembler.discard(meta.get("id"))
            return False
        preview = normalize_live_text(raw, True, minimum_alnum=1)
        if not preview:
            return False
        if stream_id not in self._streams and len(self._streams) >= _MAX_STREAMS:
            oldest = next(
                (
                    key for key in self._stream_events
                    if key != self._selected_stream
                    and key != self._selected_secondary_stream
                    and key != self._selected_speaker_stream
                ),
                next(iter(self._stream_events)),
            )
            self._widgets.forget_stream(oldest)
            self._streams.pop(oldest)
            self._stream_events.pop(oldest)
            self._stream_priorities.pop(oldest, None)
            self._stream_order.pop(oldest, None)
        if stream_id not in self._streams:
            self._stream_order[stream_id] = self._next_stream_order
            self._next_stream_order += 1
        raw_priority = event.get("priority")
        priority = raw_priority if isinstance(raw_priority, int) and not isinstance(raw_priority, bool) else 0
        self._stream_priorities[stream_id] = max(self._stream_priorities.get(stream_id, 0), priority)
        label = event.get("label") or event.get("hook")
        self._streams[stream_id] = HookStream(
            stream_id, label if isinstance(label, str) else stream_id, preview[:_MAX_PREVIEW_LENGTH],
        )
        # On a dialogue stream only a complete turn may replace the replay source.
        if (stream_id not in self._stream_events or not isinstance(meta, dict)
                or stream_id not in (self._selected_stream, self._selected_secondary_stream)):
            self._stream_events[stream_id] = event
        self._stream_events.move_to_end(stream_id)
        if (
            self._selected_speaker_stream is None
            and isinstance(self._saved_speaker_stream, str)
            and self._saved_speaker_stream
            and stream_id == self._saved_speaker_stream
            and stream_id != self._selected_stream
            and stream_id != self._saved_stream
            and stream_id != self._selected_secondary_stream
            and not (self._dual_streams and stream_id == self._saved_secondary_stream)
        ):
            self._selected_speaker_stream = stream_id
        if (
            isinstance(self._selected_speaker_stream, str)
            and self._selected_speaker_stream
            and stream_id == self._selected_speaker_stream
        ):
            sp = normalize_live_text(raw, False, minimum_alnum=1)[:_MAX_SPEAKER_LENGTH]
            if sp:
                now = monotonic()
                self._paired_speaker_text = sp
                self._paired_speaker_at = now
                if (
                    self._previous
                    and self._previous_speaker == ""
                    and (now - self._last_dialogue_queued_at) <= _LATE_SPEAKER_CATCHUP_SECONDS
                ):
                    return self._requeue_late_speaker_locked(sp)
            return False
        is_primary_auto = event.get("auto_select") is True and priority >= 95
        saved_allows_auto = self._saved_stream is None or (
            is_primary_auto and _is_fallback_stream_id(self._saved_stream)
        )
        allow_primary_auto = (
            not self._primary_disabled
            and stream_id != self._selected_secondary_stream
            and not (
                self._dual_streams
                and self._selected_secondary_stream is not None
                and self._saved_stream is None
            )
        )
        if self._selected_stream is None:
            if not self._primary_disabled and stream_id == self._saved_stream:
                self._selected_stream = stream_id
                if self._selected_secondary_stream == stream_id:
                    self._selected_secondary_stream = None
                    self._slots[1].clear()
            elif allow_primary_auto and is_primary_auto and saved_allows_auto:
                self._selected_stream = stream_id
                if self._selected_secondary_stream == stream_id:
                    self._selected_secondary_stream = None
                    self._slots[1].clear()
                with suppress(OSError):
                    self._save_stream(stream_id)
                return self._queue_event(event, record_dialogue_time=True, gather=True)
            elif allow_primary_auto and self._saved_stream is None and self._dialogue is not None:
                speaker = self._resolve_effective_speaker_locked(event)
                dialogue = self._dialogue.read(event, speaker=speaker)
                if dialogue:
                    self._selected_stream = stream_id
                    if self._selected_secondary_stream == stream_id:
                        self._selected_secondary_stream = None
                        self._slots[1].clear()
                    # A read-only configuration must not stop the default ATRI stream.
                    with suppress(OSError):
                        self._save_stream(stream_id)
                    return self._queue_text(dialogue, speaker, record_dialogue_time=True, gather=True)
                return False
            elif allow_primary_auto and self._saved_stream is None and event.get("auto_select") is True:
                self._selected_stream = stream_id
                if self._selected_secondary_stream == stream_id:
                    self._selected_secondary_stream = None
                    self._slots[1].clear()
                with suppress(OSError):
                    self._save_stream(stream_id)
                return self._queue_event(event, record_dialogue_time=True, gather=True)
        elif (
            allow_primary_auto
            and self._selected_stream != stream_id
            and not self._manual_stream_selected
            and _is_fallback_stream_id(self._selected_stream)
            and is_primary_auto
        ):
            self._selected_stream = stream_id
            if self._selected_secondary_stream == stream_id:
                self._selected_secondary_stream = None
                self._slots[1].clear()
            self._clear_slot0_and_context_locked()
            with suppress(OSError):
                self._save_stream(stream_id)
            return self._queue_event(event, record_dialogue_time=True, gather=True)
        if self._selected_stream == stream_id:
            return self._queue_event(event, record_dialogue_time=True, gather=True)
        if (
            self._dual_streams
            and self._selected_secondary_stream is None
            and isinstance(self._saved_secondary_stream, str)
            and self._saved_secondary_stream
            and stream_id == self._saved_secondary_stream
            and stream_id != self._selected_stream
            and stream_id != self._saved_stream
            and stream_id != self._selected_speaker_stream
        ):
            self._selected_secondary_stream = stream_id
        if self._dual_streams and self._selected_secondary_stream == stream_id:
            return self._queue_slot_event_locked(1, event, record_dialogue_time=False, gather=True)
        return False

    def _resolve_effective_speaker_locked(self, event) -> str:
        if self._selected_speaker_stream == "":
            return ""
        if isinstance(self._selected_speaker_stream, str) and self._selected_speaker_stream:
            if (
                self._paired_speaker_text
                and (monotonic() - self._paired_speaker_at) <= _SPEAKER_PAIR_WINDOW_SECONDS
            ):
                return self._paired_speaker_text
            return ""
        return _event_speaker(event)

    def _requeue_late_speaker_locked(self, speaker: str, name_sources=()) -> bool:
        if not self._previous:
            return False
        slot0 = self._slots[0]
        norm_sp = normalize_live_text(speaker, False, minimum_alnum=1) if isinstance(speaker, str) and speaker else ""
        if not norm_sp:
            return False
        current = slot0.last_single
        if current is None or not current.accepts_speaker:
            return False
        sources = current.sources + name_sources
        if self._dialogue is not None:
            self._dialogue.update_speaker(norm_sp)
        if (
            slot0.gathering
            and slot0.dirty
            and len(slot0.pending_items) == 1
            and slot0.pending_items[0] == current and not current.speaker
        ):
            slot0.last_single = replace(current, speaker=norm_sp, sources=sources)
            slot0.pending_items[0] = slot0.last_single
            self._previous_speaker = norm_sp
            self._pending_speaker = norm_sp
            return False
        if (
            self._contextual
            and self._history
            and self._published_revision == self._revision
            and self._history[-1][:2] == ("", self._previous)
        ):
            self._history.pop()
            self._published_revision = None
        if current.sources:
            slot0.pending_items = [t for t in slot0.pending_items if t != current]
            slot0.active_items = [it for it in slot0.active_items if it.as_turn() != current]
            self._refresh_widget_layout()
        return self._queue_slot_text_locked(
            0, self._previous, norm_sp, role=current.role, turn_id=current.turn_id, sources=sources,
            completeness=current.completeness, speaker_evidence=current.speaker_evidence,
        )

    def _queue_event(self, event, *, record_dialogue_time: bool = False, gather: bool = False):
        return self._queue_slot_event_locked(0, event, record_dialogue_time=record_dialogue_time, gather=gather)

    def _queue_slot_event_locked(
        self,
        slot_index: int,
        event,
        *,
        record_dialogue_time: bool = False,
        gather: bool = False,
    ) -> bool:
        if not self._widgets.current(event.get("_sources", ())):
            return False
        role, turn_id = "unknown", ""
        meta = event.get("turn")
        if isinstance(meta, dict):
            slot = self._slots[slot_index]
            if (slot_index == 0 and meta.get("role") == "speaker" and meta.get("partial") is not True
                    and self._selected_speaker_stream is None and slot.last_single
                    and slot.last_single.role == "dialogue" and slot.last_single.turn_id
                    and slot.last_single.turn_id == meta.get("id") and not slot.last_single.speaker
                    and monotonic() - self._last_dialogue_queued_at <= _LATE_SPEAKER_CATCHUP_SECONDS):
                name = event["text"][:_MAX_SPEAKER_LENGTH]
                stream = event.get("stream", event.get("hook"))
                if stream in self._stream_events:
                    self._stream_events[stream] = dict(
                        self._stream_events[stream], speaker=name,
                        _sources=slot.last_single.sources + event.get("_sources", ()),
                    )
                return self._requeue_late_speaker_locked(name, event.get("_sources", ()))
            event = slot.assembler.feed(
                event, perf_counter(), _BURST_MAX_WINDOW_SECONDS, _SPEAKER_PAIR_WINDOW_SECONDS,
            )
            if event is None:
                self._trace.record("no_turn")
                return False
            role, turn_id = event["turn"]["role"], event["turn"]["id"]
            stream = event.get("stream", event.get("hook"))
            if stream in self._stream_events:
                self._stream_events[stream] = event
        speaker = ""
        if slot_index == 0 and role not in ("choice", "narration"):
            speaker = self._resolve_effective_speaker_locked(event)
        if slot_index == 0 and self._dialogue is not None and event.get("hook") in ("EmbedKrkrZ", "Kirikiri"):
            text = self._dialogue.read(event, speaker=speaker)
        else:
            text = event.get("text")
        if isinstance(text, str) and text:
            return self._queue_slot_text_locked(
                slot_index, text, speaker, role=role, turn_id=turn_id,
                sources=event.get("_sources", ()),
                completeness=event.get("turn", {}).get("completeness", "legacy"),
                speaker_evidence=_event_speaker(event),
                record_dialogue_time=record_dialogue_time, gather=gather,
            )
        return False

    def _queue_text(self, text, speaker="", *, record_dialogue_time: bool = False, gather: bool = False):
        return self._queue_slot_text_locked(
            0, text, speaker, record_dialogue_time=record_dialogue_time, gather=gather,
        )

    def _has_secondary_active_locked(self) -> bool:
        return bool(self._dual_streams and self._selected_secondary_stream)

    def _is_dual_active_locked(self) -> bool:
        return bool(
            self._dual_streams
            and (self._selected_stream or self._slots[0].active_items or self._slots[0].pending_items)
            and (self._selected_secondary_stream or self._slots[1].active_items or self._slots[1].pending_items)
        )

    def _is_cross_slot_duplicate_locked(
        self,
        slot_index: int,
        canon_key: str,
        norm_speaker: str,
        now_pc: float,
    ) -> bool:
        if not self._is_dual_active_locked() or not canon_key:
            return False

        def is_duplicate(item):
            return not item.sources and item.role == "unknown" and not item.turn_id and canonical_live_key(item.text) == canon_key

        other = self._slots[1 - slot_index]
        if other.pending_items and (now_pc - other.last_queued_pc) <= _CROSS_SLOT_DEDUP_SECONDS:
            if any(is_duplicate(item) for item in other.pending_items):
                if slot_index == 0 and norm_speaker and other.gathering:
                    other.pending_items = [
                        item for item in other.pending_items if not is_duplicate(item)
                    ]
                    if not other.pending_items:
                        other.dirty = False
                        other.gathering = False
                        other.last_single = None
                    return False
                return True
        if other.active_items and (now_pc - other.updated_at_pc) <= _CROSS_SLOT_DEDUP_SECONDS:
            if any(not it.sources and it.role == "unknown" and not it.turn_id and it.canon_key == canon_key
                   for it in other.active_items):
                return True
        return False

    def _merge_pending_redraw_locked(self, slot: _SlotState, turn: HookTurn) -> bool:
        if not turn.sources or not slot.pending_items:
            return False
        inflight_turns = {id(task.turn) for task in self._inflight_tasks}
        turn_script = self._lookup_hook_script(turn.text)
        for idx in range(len(slot.pending_items) - 1, -1, -1):
            prior = slot.pending_items[idx]
            if id(prior) in inflight_turns:
                continue
            if (
                is_widget_redraw(prior, turn, same_burst=True)
                and self._lookup_hook_script(prior.text) == turn_script
            ):
                slot.pending_items[idx] = turn
                return True
        return False

    def _queue_slot_text_locked(
        self,
        slot_index: int,
        text: str,
        speaker: str = "",
        *,
        record_dialogue_time: bool = False,
        gather: bool = False,
        role: str = "unknown",
        turn_id: str = "",
        sources: tuple[WidgetVersion, ...] = (),
        completeness: str = "legacy",
        speaker_evidence: str = "",
    ) -> bool:
        if completeness not in ("legacy", "full") or role == "speaker":
            self._trace.record("incomplete_turn")
            return False
        normalized = normalize_live_text(text, True, minimum_alnum=1)
        norm_speaker = (
            normalize_live_text(speaker, False, minimum_alnum=1)
            if slot_index == 0 and isinstance(speaker, str) and speaker
            else ""
        )
        if not normalized:
            return False
        now_pc = perf_counter()
        turn = HookTurn(
            normalized, norm_speaker, role, turn_id, sources,
            completeness=completeness, speaker_evidence=speaker_evidence,
        )
        if not sources and role == "unknown" and not turn_id and self._is_cross_slot_duplicate_locked(
            slot_index, canonical_live_key(normalized), norm_speaker, now_pc,
        ):
            return False

        use_burst_gather = gather and not (
            self._dialogue is not None and not self._has_secondary_active_locked()
        )
        slot = self._slots[slot_index]

        if use_burst_gather and slot.gathering and slot.dirty:
            limit = _MAX_CHOICE_ITEMS if sources or role == "choice" else _MAX_BURST_ITEMS
            # Merge wrap-only redraws against any unsubmitted pending item.
            # The latest widget becomes the owner, so clearing a superseded widget cannot hide it.
            if not self._merge_pending_redraw_locked(slot, turn) and not add_to_burst(
                slot.pending_items, turn, limit,
            ):
                return False
            slot.gather_deadline = min(
                slot.gather_started_at + _BURST_MAX_WINDOW_SECONDS,
                max(slot.gather_deadline, now_pc + _BURST_EXTEND_STEP_SECONDS),
            )
            slot.last_queued_pc = now_pc
            slot.last_single = slot.pending_items[0] if len(slot.pending_items) == 1 else None
            if slot_index == 0:
                if record_dialogue_time:
                    self._last_dialogue_queued_at = monotonic()
                self._previous = self._pending = slot.last_single.text if slot.last_single else None
                self._previous_speaker = self._pending_speaker = norm_speaker if slot.last_single else ""
            return False

        if sources:
            # A pending batch may already be inside the model. Keep its valid
            # siblings until commit, then consume only the exact submitted turns.
            if turn in slot.pending_items or any(it.as_turn() == turn for it in slot.active_items):
                return False
            if not self._merge_pending_redraw_locked(slot, turn):
                slot.pending_items.append(turn)
            slot.last_single = turn
            slot.dirty = True
            slot.gathering = use_burst_gather
            slot.last_queued_pc = slot.gather_started_at = now_pc
            slot.gather_deadline = now_pc + (_BURST_GATHER_SECONDS if use_burst_gather else 0)
            if slot_index == 0:
                self._published_revision = None
                self._previous = self._pending = normalized
                self._previous_speaker = self._pending_speaker = norm_speaker
                if record_dialogue_time:
                    self._last_dialogue_queued_at = monotonic()
            self._condition.notify_all()
            return False

        if slot.last_single == turn:
            return False
        if (
            not slot.pending_items
            and len(slot.active_items) > 1
            and any(it.as_turn() == turn for it in slot.active_items)
        ):
            slot.shadow_active_hit = (turn, now_pc)
            return False

        prev_shadow, slot.shadow_active_hit = slot.shadow_active_hit, None
        if record_dialogue_time and slot_index == 0:
            self._last_dialogue_queued_at = monotonic()
        if (
            use_burst_gather
            and prev_shadow is not None
            and (now_pc - prev_shadow[1]) <= _BURST_EXTEND_STEP_SECONDS
            and prev_shadow[0] != turn
        ):
            slot.pending_items = [prev_shadow[0], turn]
            slot.last_single = None
        else:
            slot.pending_items = [turn]
            slot.last_single = turn
        slot.dirty = True
        slot.last_queued_pc = now_pc
        if use_burst_gather:
            slot.gathering = True
            slot.gather_started_at = now_pc
            slot.gather_deadline = now_pc + _BURST_GATHER_SECONDS
        else:
            slot.gathering = False
            slot.gather_started_at = now_pc
            slot.gather_deadline = now_pc
        if slot_index == 0:
            if len(slot.pending_items) == 1:
                self._previous = normalized
                self._previous_speaker = norm_speaker
                self._pending = normalized
                self._pending_speaker = norm_speaker
            else:
                self._previous = None
                self._previous_speaker = ""
                self._pending = None
                self._pending_speaker = ""
        self._revision += 1
        self._result = None
        self._condition.notify_all()
        return True

    def streams(self) -> tuple[HookStream, ...]:
        with self._condition:
            return tuple(
                sorted(
                    self._streams.values(),
                    key=lambda s: (-self._stream_priorities.get(s.id, 0), self._stream_order.get(s.id, 0)),
                )
            )

    @property
    def selected_stream(self) -> str | None:
        with self._condition:
            return self._selected_stream

    @property
    def selected_secondary_stream(self) -> str | None:
        with self._condition:
            return self._selected_secondary_stream if self._dual_streams else None

    @property
    def selected_speaker_stream(self) -> str | None:
        with self._condition:
            return self._selected_speaker_stream

    def _deactivate_secondary_slot_locked(self):
        slot0, slot1 = self._slots
        had_slot1 = bool(slot1.active_items or slot1.pending_items or slot1.dirty)
        prev_secondary = self._selected_secondary_stream
        self._selected_secondary_stream = None
        slot1.clear()
        if prev_secondary:
            self._widgets.reset_stream(prev_secondary)
        if slot0.dirty or slot0.pending_items:
            slot0.dirty = True
            slot0.gathering = False
            self._revision += 1
            self._result = None
            self._condition.notify_all()
            return self._capture_inflight(self._inflight_models)
        inflight = self._capture_inflight(self._inflight_models)
        if had_slot1 or inflight[0] is not None:
            self._revision += 1
        self._result = _build_combined_subtitle(slot0.active_items, is_partial=False)
        self._condition.notify_all()
        return inflight

    def select_stream(self, stream_id: str | None) -> None:
        inflight = (None, None)
        with self._condition:
            if self._closed:
                raise ValueError("The selected text stream is unavailable.")
            if stream_id is not None and not isinstance(stream_id, str):
                raise ValueError("The selected text stream is unavailable.")
            next_primary = stream_id if isinstance(stream_id, str) and stream_id else None
            if next_primary is None:
                self._manual_stream_selected = True
                self._primary_disabled = True
                if self._saved_stream is not None:
                    self._save_stream_config_locked(dialogue_stream=None)
                if (
                    self._selected_stream is not None
                    or self._slots[0].active_items
                    or self._slots[0].pending_items
                ):
                    prev_stream = self._selected_stream
                    self._selected_stream = None
                    self._clear_slot0_and_context_locked()
                    if prev_stream:
                        self._widgets.reset_stream(prev_stream)
                    self._condition.notify_all()
                    inflight = self._capture_inflight(self._inflight_models)
            else:
                if next_primary not in self._streams:
                    raise ValueError("The selected text stream is unavailable.")
                self._manual_stream_selected = True
                self._primary_disabled = False
                secondary_collided = (
                    next_primary == self._selected_secondary_stream
                    or next_primary == self._saved_secondary_stream
                )
                next_secondary = None if secondary_collided else self._saved_secondary_stream
                speaker_collided = (
                    next_primary == self._selected_speaker_stream
                    or next_primary == self._saved_speaker_stream
                )
                next_speaker = None if speaker_collided else self._saved_speaker_stream
                if (
                    next_primary != self._saved_stream
                    or next_secondary != self._saved_secondary_stream
                    or next_speaker != self._saved_speaker_stream
                ):
                    self._save_stream_config_locked(
                        dialogue_stream=next_primary,
                        secondary_stream=next_secondary,
                        speaker_stream=next_speaker,
                    )
                if secondary_collided:
                    self._selected_secondary_stream = None
                    self._slots[1].clear()
                if speaker_collided:
                    self._selected_speaker_stream = None
                    self._paired_speaker_text = ""
                    self._paired_speaker_at = 0.0
                if next_primary != self._selected_stream or speaker_collided or secondary_collided:
                    prev_stream = self._selected_stream
                    self._selected_stream = next_primary
                    self._clear_slot0_and_context_locked()
                    if prev_stream and prev_stream != next_primary:
                        self._widgets.reset_stream(prev_stream)
                    self._widgets.reset_stream(next_primary)
                    self._queue_event(self._stream_events[next_primary])
                    inflight = self._capture_inflight(self._inflight_models)
        self._invoke_cancel(*inflight)

    def select_secondary_stream(self, stream_id: str | None) -> None:
        inflight = (None, None)
        with self._condition:
            if self._closed:
                raise ValueError("Text Hook session is closed.")
            if stream_id is not None and not isinstance(stream_id, str):
                raise ValueError("Invalid secondary stream identifier.")
            next_secondary = stream_id if isinstance(stream_id, str) and stream_id else None
            if next_secondary is None:
                if self._saved_secondary_stream is not None:
                    self._save_stream_config_locked(secondary_stream=None)
                if (
                    self._selected_secondary_stream is not None
                    or self._slots[1].active_items
                    or self._slots[1].pending_items
                ):
                    inflight = self._deactivate_secondary_slot_locked()
            else:
                if next_secondary not in self._streams or next_secondary == self._selected_stream:
                    raise ValueError("The selected secondary text stream is unavailable.")
                speaker_collided = (
                    next_secondary == self._selected_speaker_stream
                    or next_secondary == self._saved_speaker_stream
                )
                next_speaker = None if speaker_collided else self._saved_speaker_stream
                if (
                    next_secondary != self._saved_secondary_stream
                    or next_speaker != self._saved_speaker_stream
                ):
                    self._save_stream_config_locked(
                        secondary_stream=next_secondary,
                        speaker_stream=next_speaker,
                    )
                if speaker_collided:
                    self._selected_speaker_stream = None
                    self._paired_speaker_text = ""
                    self._paired_speaker_at = 0.0
                if self._dual_streams:
                    if next_secondary != self._selected_secondary_stream or speaker_collided:
                        prev_secondary = self._selected_secondary_stream
                        self._selected_secondary_stream = next_secondary
                        self._slots[1].clear()
                        if prev_secondary and prev_secondary != next_secondary:
                            self._widgets.reset_stream(prev_secondary)
                        self._widgets.reset_stream(next_secondary)
                        queued = False
                        if speaker_collided:
                            self._clear_slot0_and_context_locked()
                            if (
                                self._selected_stream is not None
                                and self._selected_stream in self._stream_events
                            ):
                                queued = (
                                    self._queue_event(self._stream_events[self._selected_stream])
                                    or queued
                                )
                        if next_secondary in self._stream_events:
                            queued = (
                                self._queue_slot_event_locked(
                                    1, self._stream_events[next_secondary], gather=False,
                                )
                                or queued
                            )
                        if queued:
                            inflight = self._capture_inflight(self._inflight_models)
                        else:
                            self._revision += 1
                            self._result = None if self._slots[1].dirty else _build_combined_subtitle(
                                self._slots[0].active_items, is_partial=False,
                            )
                            inflight = self._capture_inflight(self._inflight_models)
                elif speaker_collided:
                    self._clear_slot0_and_context_locked()
                    if self._selected_stream is not None and self._selected_stream in self._stream_events:
                        self._queue_event(self._stream_events[self._selected_stream])
                    inflight = self._capture_inflight(self._inflight_models)
        self._invoke_cancel(*inflight)

    def configure_dual_streams(self, enabled: bool) -> None:
        next_enabled = bool(enabled)
        inflight = (None, None)
        with self._condition:
            if self._closed or next_enabled == self._dual_streams:
                return
            self._dual_streams = next_enabled
            if next_enabled:
                saved_sec = self._saved_secondary_stream
                if (
                    isinstance(saved_sec, str)
                    and saved_sec
                    and saved_sec in self._streams
                    and saved_sec != self._selected_stream
                    and saved_sec != self._selected_speaker_stream
                ):
                    self._selected_secondary_stream = saved_sec
                    self._slots[1].clear()
                    if saved_sec in self._stream_events:
                        if self._queue_slot_event_locked(
                            1, self._stream_events[saved_sec], gather=False,
                        ):
                            inflight = self._capture_inflight(self._inflight_models)
            else:
                self._primary_disabled = False
                inflight = self._deactivate_secondary_slot_locked()
        self._invoke_cancel(*inflight)

    def select_speaker_stream(self, stream_id: str | None) -> None:
        inflight = (None, None)
        with self._condition:
            if self._closed:
                raise ValueError("Text Hook session is closed.")
            if stream_id is not None and not isinstance(stream_id, str):
                raise ValueError("Invalid speaker stream identifier.")
            if isinstance(stream_id, str) and stream_id:
                if (
                    stream_id not in self._streams
                    or stream_id == self._selected_stream
                    or stream_id == self._selected_secondary_stream
                    or (self._dual_streams and stream_id == self._saved_secondary_stream)
                ):
                    raise ValueError("The selected speaker stream is unavailable.")
            next_secondary = (
                None
                if (
                    not self._dual_streams
                    and isinstance(stream_id, str)
                    and stream_id
                    and stream_id == self._saved_secondary_stream
                )
                else _KEEP
            )
            if stream_id != self._saved_speaker_stream or next_secondary is not _KEEP:
                self._save_stream_config_locked(
                    secondary_stream=next_secondary,
                    speaker_stream=stream_id,
                )
            if stream_id != self._selected_speaker_stream:
                self._selected_speaker_stream = stream_id
                self._clear_slot0_and_context_locked()
                if isinstance(stream_id, str) and stream_id and stream_id in self._stream_events:
                    raw_sp = self._stream_events[stream_id].get("text", "")
                    sp = (
                        normalize_live_text(raw_sp, False, minimum_alnum=1)[:_MAX_SPEAKER_LENGTH]
                        if isinstance(raw_sp, str)
                        else ""
                    )
                    self._paired_speaker_text = sp
                    self._paired_speaker_at = monotonic() if sp else 0.0
                else:
                    self._paired_speaker_text = ""
                    self._paired_speaker_at = 0.0
                if self._selected_stream is not None and self._selected_stream in self._stream_events:
                    self._queue_event(self._stream_events[self._selected_stream])
                inflight = self._capture_inflight(self._inflight_models)
        self._invoke_cancel(*inflight)

    def _save_stream_config_locked(
        self,
        *,
        dialogue_stream: object = _KEEP,
        secondary_stream: object = _KEEP,
        speaker_stream: object = _KEEP,
        auto_hooks: object = _KEEP,
    ) -> None:
        next_dialogue = self._saved_stream if dialogue_stream is _KEEP else dialogue_stream
        next_secondary = (
            self._saved_secondary_stream if secondary_stream is _KEEP else secondary_stream
        )
        if not isinstance(next_secondary, str) or not next_secondary:
            next_secondary = None
        if next_dialogue is not None and next_secondary == next_dialogue:
            next_secondary = None
        next_speaker = self._saved_speaker_stream if speaker_stream is _KEEP else speaker_stream
        if isinstance(next_speaker, str) and next_speaker and (
            next_speaker == next_dialogue or next_speaker == next_secondary
        ):
            next_speaker = None
        next_auto_hooks = self._saved_auto_hooks if auto_hooks is _KEEP else auto_hooks
        if self._stream_path is not None:
            pe_fp = (
                compute_pe_fingerprint(self._game_exe)
                if (next_auto_hooks and self._game_exe is not None)
                else None
            )
            save_hook_config(
                self._stream_path,
                SavedHookConfig(
                    dialogue_stream=next_dialogue,
                    speaker_stream=next_speaker,
                    auto_hooks=next_auto_hooks,
                    secondary_dialogue_stream=next_secondary,
                    pe_fingerprint=pe_fp,
                ),
            )
        self._saved_stream = next_dialogue
        self._saved_secondary_stream = next_secondary
        self._saved_speaker_stream = next_speaker
        self._saved_auto_hooks = next_auto_hooks

    def _save_stream(self, stream_id):
        next_secondary = (
            None if self._saved_secondary_stream == stream_id else self._saved_secondary_stream
        )
        next_speaker = None if self._saved_speaker_stream == stream_id else self._saved_speaker_stream
        self._save_stream_config_locked(
            dialogue_stream=stream_id,
            secondary_stream=next_secondary,
            speaker_stream=next_speaker,
        )

    def _snapshot_slots_for_requeue_locked(self) -> tuple[list[HookTurn], list[HookTurn]]:
        def snapshot(slot):
            if slot.pending_items:
                return [item.as_turn() for item in slot.active_items if item.sources] + list(slot.pending_items)
            return [item.as_turn() for item in slot.active_items]

        items0 = snapshot(self._slots[0])
        if not items0 and self._previous is not None:
            items0 = [self._slots[0].last_single or HookTurn(self._previous, self._previous_speaker)]
        return items0, snapshot(self._slots[1]) if self._dual_streams else []

    def _restore_requeued_slots_locked(
        self,
        items0: list[HookTurn],
        items1: list[HookTurn],
    ) -> None:
        now_pc = perf_counter()
        slot0, slot1 = self._slots
        if items0:
            slot0.pending_items = list(items0)
            slot0.last_single = items0[0] if len(items0) == 1 else None
            slot0.shadow_active_hit = None
            slot0.dirty = True
            slot0.gathering = False
            slot0.gather_started_at = now_pc
            slot0.gather_deadline = now_pc
            slot0.last_queued_pc = now_pc
            if len(items0) == 1:
                self._previous, self._previous_speaker = items0[0].text, items0[0].speaker
                self._pending, self._pending_speaker = self._previous, self._previous_speaker
        if self._dual_streams and items1:
            slot1.pending_items = list(items1)
            slot1.last_single = items1[0] if len(items1) == 1 else None
            slot1.shadow_active_hit = None
            slot1.dirty = True
            slot1.gathering = False
            slot1.gather_started_at = now_pc
            slot1.gather_deadline = now_pc
            slot1.last_queued_pc = now_pc
        if items0 or (self._dual_streams and items1):
            self._revision += 1
            self._result = None
            self._condition.notify_all()

    def configure_context(self, *, history_turns, rules):
        if not valid_history_turns(history_turns) or not isinstance(rules, str):
            raise ValueError("Invalid live translation context settings.")
        inflight = (None, None)
        with self._condition:
            if self._closed or not self._contextual:
                return
            rules_changed = rules != self._rules
            if not rules_changed and history_turns == self._history.maxlen:
                return
            self._rules = rules
            if rules_changed:
                self._history.clear()
                self._published_revision = None
            elif self._history and self._published_revision == self._revision:
                # The line being retranslated must not appear in its own context.
                self._history.pop()
                self._published_revision = None
            items0, items1 = self._snapshot_slots_for_requeue_locked()
            self._cache.clear()
            self._clear_subtitle()
            self._history = deque(self._history, maxlen=history_turns)
            self._restore_requeued_slots_locked(items0, items1)
            inflight = self._capture_inflight(self._inflight_models)
        self._invoke_cancel(*inflight)

    def configure_temperature(self, temperature: float, *, requeue: bool = True) -> None:
        normalized = normalize_qwen_temperature(temperature)
        inflight = (None, None)
        with self._condition:
            if self._closed:
                return
            self._qwen_temperature = normalized
            models = self._models
            if models is not None:
                set_temp = getattr(models, "set_qwen_temperature", None)
                if callable(set_temp):
                    set_temp(normalized)
            if not self._contextual:
                return
            self._cache.clear()
            if requeue:
                if self._history and self._published_revision == self._revision:
                    self._history.pop()
                    self._published_revision = None
                items0, items1 = self._snapshot_slots_for_requeue_locked()
                self._clear_subtitle()
                self._restore_requeued_slots_locked(items0, items1)
                inflight = self._capture_inflight(self._inflight_models)
                self._condition.notify_all()
        self._invoke_cancel(*inflight)

    def _has_script_entries(self) -> bool:
        return self._game_script is not None and bool(self._game_script.entries)

    _capture_inflight = staticmethod(capture_inflight_request)

    @staticmethod
    def _invoke_cancel(models, request_id: int | None = None) -> None:
        cancel_inflight_request(
            models, request_id, log=_LOG, message="Error cancelling text hook translation request",
        )

    @contextmanager
    def _track_inflight(self, models, revision: int, tasks):
        with self._condition:
            if self._closed or revision != self._revision:
                raise LiveRequestCancelled("Stale text hook translation request cancelled")
            if not any(self._task_current(task) for task in tasks):
                raise LiveRequestCancelled("Source changed before translation")
            self._inflight_models = models
            self._inflight_tasks = tuple(tasks)
        try:
            yield
            with self._condition:
                if self._closed or revision != self._revision:
                    raise LiveRequestCancelled("Stale text hook result discarded")
        finally:
            with self._condition:
                if self._inflight_models is models:
                    self._inflight_models = None
                    self._inflight_tasks = ()
                    self._inflight_active_task = None

    @contextmanager
    def _track_active_task(self, revision: int, task: _PendingTranslateTask):
        with self._condition:
            if self._closed or revision != self._revision or not self._task_current(task):
                raise LiveRequestCancelled("Active text hook task superseded before model call")
            self._inflight_active_task = task
        try:
            yield
        finally:
            with self._condition:
                if self._inflight_active_task is task:
                    self._inflight_active_task = None

    def _requeue_for_script_change_locked(self):
        if self._contextual and self._history and self._published_revision == self._revision:
            # Avoid duplicating the current line when re-evaluating with a different script state.
            self._history.pop()
            self._published_revision = None
        items0, items1 = self._snapshot_slots_for_requeue_locked()
        self._cache.clear()
        self._clear_subtitle()
        self._restore_requeued_slots_locked(items0, items1)
        inflight = self._capture_inflight(self._inflight_models)
        self._condition.notify_all()
        return inflight

    def refresh_game_script(self) -> None:
        inflight = (None, None)
        with self._condition:
            if self._closed or self._game_script is None:
                return
            inflight = self._requeue_for_script_change_locked()
        self._invoke_cancel(*inflight)

    def configure_script(self, game_script: GameScript | None) -> None:
        inflight = (None, None)
        with self._condition:
            if self._closed or game_script is self._game_script:
                return
            self._game_script = game_script
            inflight = self._requeue_for_script_change_locked()
        self._invoke_cancel(*inflight)

    def _should_locate(self):
        return self._detector_factory is not None

    def _ensure_client(self, attr, factory):
        with self._condition:
            if self._closed:
                return None
            existing = getattr(self, attr)
            if existing is not None:
                return existing
        created = factory()
        with self._condition:
            if self._closed:
                discard = created
                client = None
            elif getattr(self, attr) is None:
                if attr == "_models" and self._qwen_temperature is not None:
                    set_temp = getattr(created, "set_qwen_temperature", None)
                    if callable(set_temp):
                        set_temp(self._qwen_temperature)
                setattr(self, attr, created)
                client = created
                discard = None
            else:
                client = getattr(self, attr)
                discard = created
        if discard is not None:
            with suppress(Exception):
                discard.close()
        return client

    def _ensure_models(self):
        models = self._ensure_client("_models", self._models_factory)
        if models is not None:
            with self._condition:
                self._preload_models = False
        return models

    def _ensure_detector(self):
        with self._condition:
            if (self._closed or not self._should_locate()
                    or monotonic() < self._detector_retry_at):
                return None
            detector = self._detector
            factory = self._detector_factory
        if detector is not None:
            return detector
        return self._ensure_client("_detector", factory)

    def _ensure_anchor_rec(self):
        with self._condition:
            if (
                self._closed
                or self._anchor_rec_disabled
                or self._ocr_probe_factory is None
                or monotonic() < self._anchor_rec_retry_at
            ):
                return None
            anchor_rec = self._anchor_rec
            factory = self._ocr_probe_factory
        if anchor_rec is not None:
            return anchor_rec
        return self._ensure_client("_anchor_rec", factory)

    def _submit_locate(self, target_texts: tuple[str, ...] | None = None):
        if self._closed or not self._should_locate():
            return None
        if target_texts is None:
            targets = self._active_locate_targets
        else:
            targets = tuple(target_texts)
        if self._locate_executor is None:
            self._locate_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="text-hook-locate",
            )
        return self._locate_executor.submit(self._locate_subtitles, targets)

    def _cached_dialogue_box(self):
        with self._condition:
            if not self._should_locate():
                return None, None
            last = self._last_box
        if last is None:
            return None, None
        last_size, last_box = last
        if last_box is None:
            return None, None
        try:
            region = self._target.bounds()
        except (OSError, RuntimeError, TypeError, ValueError, Win32Error):
            return None, None
        if isinstance(region, (tuple, list)) and len(region) == 4 and tuple(region[2:]) == last_size:
            return last_size, last_box
        return None, None

    @staticmethod
    def _unpack_locate_result(raw_locate, target_count: int) -> _LocateOutcome | None:
        if isinstance(raw_locate, _LocateOutcome):
            return raw_locate
        if isinstance(raw_locate, tuple) and len(raw_locate) == 2:
            l_size, l_box = raw_locate
            boxes = (l_box,) + (None,) * max(0, target_count - 1) if target_count > 0 else ()
            return _LocateOutcome(
                size=l_size,
                boxes=boxes,
                ocr_texts=("",) * target_count,
                rec_used=False,
                frame_captured=l_size is not None,
                is_legacy_atri=True,
            )
        return None

    def _has_dirty_slot_locked(self) -> bool:
        return bool(
            (self._slots[0].dirty and self._slots[0].pending_items)
            or (self._dual_streams and self._slots[1].dirty and self._slots[1].pending_items)
        )

    def _next_gather_wait_locked(self) -> float:
        now_pc = perf_counter()
        remaining = 0.0
        if self._slots[0].dirty and self._slots[0].gathering:
            remaining = max(remaining, self._slots[0].gather_deadline - now_pc)
        if self._dual_streams and self._slots[1].dirty and self._slots[1].gathering:
            remaining = max(remaining, self._slots[1].gather_deadline - now_pc)
        return remaining

    def _abort_inflight_turn(
        self,
        revision: int,
        locate_future,
        *,
        restore_dirty_0: bool = False,
        restore_dirty_1: bool = False,
    ) -> None:
        if locate_future is not None:
            locate_future.cancel()
        with self._condition:
            if not self._closed:
                if restore_dirty_0 and not self._slots[0].dirty and self._slots[0].pending_items:
                    self._slots[0].dirty = True
                    self._slots[0].gathering = False
                if (
                    restore_dirty_1
                    and self._dual_streams
                    and not self._slots[1].dirty
                    and self._slots[1].pending_items
                ):
                    self._slots[1].dirty = True
                    self._slots[1].gathering = False
            if (
                not self._closed
                and revision == self._revision
                and self._result is not None
                and self._result.is_partial
            ):
                self._result = None

    def _lookup_hook_script(self, text):
        return self._game_script.lookup(text) if self._has_script_entries() else None

    def _make_translate_task_locked(
        self,
        slot_index: int,
        turn: HookTurn,
        raw_history: tuple[tuple[str, str, str], ...],
    ) -> _PendingTranslateTask:
        text, speaker = turn.text, turn.speaker
        slot = self._slots[slot_index]
        within_redraw_window = (
            slot.updated_at_pc > 0.0
            and (perf_counter() - slot.updated_at_pc) <= _WIDGET_REDRAW_WINDOW_SECONDS
        )
        redraw = next((
            item for item in slot.active_items
            if is_widget_redraw(item.as_turn(), turn, same_burst=within_redraw_window)
        ), None)
        echo = (speaker, redraw.source if redraw else text)
        history = raw_history[:-1] if self._contextual and raw_history and raw_history[-1][:2] == echo else raw_history
        script_hit = self._lookup_hook_script(text)
        role = "dialogue" if turn.role == "unknown" else turn.role
        cache_key = (
            contextual_cache_key(role, speaker, self._rules, text, (), history)
            if self._contextual else text
        )
        translated = (
            script_hit
            if script_hit is not None
            else read_cached_translation(self._cache, cache_key)
        )
        if (translated is None and redraw is not None and not self._contextual
                and self._lookup_hook_script(redraw.source) is None):
            translated = read_cached_translation(self._cache, redraw.cache_key)
            if translated == redraw.translation:
                # Keep using the original direct cache key for this redraw chain.
                cache_key = redraw.cache_key
            else:
                translated = None
        from_script = script_hit is not None
        cache_hit = not from_script and translated is not None
        self._trace.record("script" if from_script else "cache_hit" if cache_hit else "model_item")
        return _PendingTranslateTask(
            turn=turn,
            slot_index=slot_index,
            history=history,
            cache_key=cache_key,
            from_script=from_script,
            cache_hit=cache_hit,
            translated=translated,
            redraw_of=redraw,
        )

    @staticmethod
    def _widget_order(item):
        return min((source.order for source in item.sources), default=-1)

    def _advance_widget_display(self, slot, tasks):
        widget_ids = {
            (source.stream, source.object_id) for task in tasks for source in task.turn.sources
        }
        if not widget_ids:
            return (), False
        choice_groups = {task.turn.turn_id for task in tasks if task.turn.role == "choice" and task.turn.turn_id}
        redraws = {id(task.redraw_of) for task in tasks if task.redraw_of is not None}
        if redraws:
            slot.active_items = [item for item in slot.active_items if id(item) not in redraws]
            self._refresh_widget_layout()
        if widget_ids <= slot.display_widgets or choice_groups & slot.display_choice_groups:
            verify = tuple(
                it for it in slot.active_items
                if it.sources and self._widgets.current(it.sources)
                and not ({(s.stream, s.object_id) for s in it.sources} <= widget_ids)
            )
            return verify, False

        # A new group in the same slot supersedes older fallback subtitles.
        # Keep located candidates visible (and leave display_widgets intact until
        # commit) so an offscreen backlog widget or aborted batch cannot flash
        # the overlay blank or corrupt display_widgets.
        candidates = tuple(it for it in slot.active_items if it.sources and it.box is not None and it.matched_ocr)
        candidate_ids = {id(it) for it in candidates}
        kept = [it for it in slot.active_items if id(it) in candidate_ids]
        if len(kept) != len(slot.active_items):
            slot.active_items = kept
            self._refresh_widget_layout()
        return candidates, True

    @staticmethod
    def _ocr_confirms_item(item: _ActiveSlotItem, box: Box | None, ocr_text: str, *, reset_group: bool) -> bool:
        if box is None:
            return False
        if reset_group or item.matched_ocr:
            return bool(ocr_text) and " ".join(ocr_text.split()) == " ".join(item.matched_ocr.split())
        return bool(ocr_text)

    def _reconcile_slot_survivors(self, slot, candidates, reset_group, outcome, offset, completed):
        candidate_ids = {id(item) for item in candidates}
        if reset_group and candidate_ids:
            slot.active_items = [it for it in slot.active_items if id(it) not in candidate_ids]
        if outcome is None or not outcome.frame_captured or not outcome.rec_used or not outcome.size:
            return
        occupied = {item.box for item in completed if item.box is not None}
        confirmed: list[_ActiveSlotItem] = []
        for idx, item in enumerate(candidates, offset):
            box = outcome.boxes[idx] if idx < len(outcome.boxes) else None
            text = outcome.ocr_texts[idx] if idx < len(outcome.ocr_texts) else ""
            if (
                self._ocr_confirms_item(item, box, text, reset_group=reset_group)
                and box not in occupied
                and self._widgets.current(item.sources)
            ):
                confirmed.append(replace(item, size=outcome.size, box=box, matched_ocr=text))
                occupied.add(box)
        if reset_group:
            slot.active_items.extend(confirmed)
        elif candidates:
            slot.active_items = [*(it for it in slot.active_items if id(it) not in candidate_ids), *confirmed]
        live_widgets = {
            (source.stream, source.object_id)
            for item in (*slot.active_items, *completed)
            for source in item.sources
            if self._widgets.current(item.sources)
        }
        if live_widgets:
            slot.display_widgets = live_widgets

    def _split_unlocated_siblings(self, slot, next_slot, outcome, *, deferred=()):
        slot.pending_relocate_items.clear()
        survivors = [it for it in slot.active_items if it.sources and self._widgets.current(it.sources)]
        combined = [*survivors, *next_slot]
        if (
            outcome is not None
            and outcome.frame_captured
            and outcome.rec_used
            and (len(combined) + len(deferred)) >= 2
            and any(it.box is not None for it in combined)
            and (bool(deferred) or any(it.box is None and it.sources for it in combined))
        ):
            slot.pending_relocate_items = [
                *[it for it in combined if it.box is None and it.sources],
                *deferred,
            ]
            if survivors:
                slot.active_items = [it for it in survivors if it.box is not None]
            return [it for it in next_slot if it.box is not None or not it.sources]
        return next_slot

    def _finish_slot_tasks(self, slot, tasks, completed, now):
        submitted = {id(task.turn) for task in tasks}
        slot.pending_items = [t for t in slot.pending_items if id(t) not in submitted]
        slot.dirty = bool(slot.pending_items)
        if any(task.turn is slot.last_single and not task.translated for task in tasks):
            # A failed item must not suppress a later retry of the same text.
            slot.last_single = None
            if slot is self._slots[0]:
                self._previous = None
                self._previous_speaker = ""
        survivors = [it for it in slot.active_items if it.sources and self._widgets.current(it.sources)]
        slot.active_items = sorted([*survivors, *completed], key=self._widget_order)
        live_widgets = {
            (source.stream, source.object_id)
            for item in slot.active_items
            for source in item.sources
            if self._widgets.current(item.sources)
        }
        pending_widget_ids = {
            (source.stream, source.object_id)
            for turn in slot.pending_items
            for source in turn.sources
        }
        for task in tasks:
            if task.deferred_unlocated:
                continue
            for source in task.turn.sources:
                key = (source.stream, source.object_id)
                if key in pending_widget_ids:
                    live_widgets.add(key)
        slot.display_widgets = live_widgets
        slot.display_choice_groups = {
            item.turn_id for item in slot.active_items if item.role == "choice" and item.turn_id
        }
        slot.updated_at_pc = now

    def _schedule_relocate_timer(self, revision: int) -> None:
        def _delayed_relocate() -> None:
            if self._stop.wait(_TYPEWRITER_RELOCATE_DELAY_SECONDS):
                return
            with self._condition:
                if self._closed or revision != self._revision or not self._should_locate():
                    return
                s0 = tuple(self._slots[0].active_items)
                s1 = tuple(self._slots[1].active_items) if self._dual_streams else ()
                p0 = tuple(self._slots[0].pending_relocate_items)
                p1 = tuple(self._slots[1].pending_relocate_items) if self._dual_streams else ()
                if not s0 and not s1 and not p0 and not p1:
                    return
                if self._locate_executor is None:
                    self._locate_executor = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="text-hook-locate",
                    )
                executor = self._locate_executor
                targets = tuple(it.source for it in (*s0, *s1, *p0, *p1))
            try:
                future = executor.submit(self._locate_subtitles, targets)
                refined = future.result()
            except (CancelledError, OSError, RuntimeError, ValueError, Win32Error):
                return
            if not isinstance(refined, _LocateOutcome) or not refined.frame_captured or refined.size is None:
                return
            with self._condition:
                if self._closed or revision != self._revision:
                    return
                cur_s0 = self._slots[0].active_items
                cur_s1 = self._slots[1].active_items if self._dual_streams else []
                cur_p0 = self._slots[0].pending_relocate_items
                cur_p1 = self._slots[1].pending_relocate_items if self._dual_streams else []
                # Same length is insufficient when a widget was replaced during OCR.
                if (
                    tuple(cur_s0) != s0
                    or tuple(cur_s1) != s1
                    or tuple(cur_p0) != p0
                    or tuple(cur_p1) != p1
                ):
                    return
                any_changed = False
                idx = 0
                raw_s0: list[tuple[_ActiveSlotItem, Box | None]] = []
                for it in cur_s0:
                    cand_box = refined.boxes[idx] if idx < len(refined.boxes) else None
                    cand_ocr = refined.ocr_texts[idx] if idx < len(refined.ocr_texts) else ""
                    idx += 1
                    if cand_box is not None and (cand_box != it.box or refined.size != it.size):
                        raw_s0.append((
                            replace(it, size=refined.size, box=cand_box, matched_ocr=cand_ocr),
                            cand_box,
                        ))
                        any_changed = True
                    else:
                        raw_s0.append((it, cand_box))
                raw_s1: list[tuple[_ActiveSlotItem, Box | None]] = []
                for it in cur_s1:
                    cand_box = refined.boxes[idx] if idx < len(refined.boxes) else None
                    cand_ocr = refined.ocr_texts[idx] if idx < len(refined.ocr_texts) else ""
                    idx += 1
                    if cand_box is not None and (cand_box != it.box or refined.size != it.size):
                        raw_s1.append((
                            replace(it, size=refined.size, box=cand_box, matched_ocr=cand_ocr),
                            cand_box,
                        ))
                        any_changed = True
                    else:
                        raw_s1.append((it, cand_box))

                def _prune_disappeared_located(raw_slot, slot):
                    items = [it for it, _ in raw_slot]
                    if (
                        not refined.rec_used
                        or len(raw_slot) < 2
                        or not any(cand_box is not None for _, cand_box in raw_slot)
                    ):
                        return items, False
                    kept = [
                        it for it, cand_box in raw_slot
                        if cand_box is not None or (it.box is None and not it.sources)
                    ]
                    if len(kept) != len(raw_slot) and kept:
                        live_widgets = {
                            (source.stream, source.object_id)
                            for item in kept
                            for source in item.sources
                            if self._widgets.current(item.sources)
                        }
                        if live_widgets:
                            slot.display_widgets = live_widgets
                        return kept, True
                    return items, False

                new_s0, pruned_0 = _prune_disappeared_located(raw_s0, self._slots[0])
                new_s1, pruned_1 = (
                    _prune_disappeared_located(raw_s1, self._slots[1])
                    if self._dual_streams
                    else ([], False)
                )
                if pruned_0 or pruned_1:
                    any_changed = True

                def _promote_pending(pending_items, active_list, slot):
                    nonlocal idx
                    promoted: list[_ActiveSlotItem] = []
                    requeue_turns: list[HookTurn] = []
                    occupied = {it.box for it in active_list if it.box is not None}
                    for it in pending_items:
                        cand_box = refined.boxes[idx] if idx < len(refined.boxes) else None
                        cand_ocr = refined.ocr_texts[idx] if idx < len(refined.ocr_texts) else ""
                        idx += 1
                        if (
                            refined.rec_used
                            and cand_box is not None
                            and cand_box not in occupied
                            and self._widgets.current(it.sources)
                        ):
                            if it.translation.strip():
                                promoted.append(
                                    replace(it, size=refined.size, box=cand_box, matched_ocr=cand_ocr),
                                )
                            else:
                                requeue_turns.append(it.as_turn())
                            occupied.add(cand_box)
                    slot.pending_relocate_items.clear()
                    if requeue_turns:
                        if len(slot.relocated_sources) > 256:
                            slot.relocated_sources.clear()
                        requeued = False
                        for turn in requeue_turns:
                            if turn.sources:
                                slot.relocated_sources.add(turn.sources)
                            if (
                                turn not in slot.pending_items
                                and not any(a.as_turn() == turn for a in active_list)
                            ):
                                slot.pending_items.append(turn)
                                requeued = True
                        if requeued:
                            slot.dirty = True
                            slot.gathering = False
                            self._condition.notify_all()
                    if promoted:
                        merged = sorted([*active_list, *promoted], key=self._widget_order)
                        live_widgets = {
                            (source.stream, source.object_id)
                            for item in merged
                            for source in item.sources
                            if self._widgets.current(item.sources)
                        }
                        if live_widgets:
                            slot.display_widgets = live_widgets
                        return merged, True
                    if pending_items:
                        live_widgets = {
                            (source.stream, source.object_id)
                            for item in active_list
                            for source in item.sources
                            if self._widgets.current(item.sources)
                        }
                        if live_widgets:
                            slot.display_widgets = live_widgets
                    return active_list, False

                if p0:
                    new_s0, promoted_0 = _promote_pending(p0, new_s0, self._slots[0])
                    if promoted_0:
                        any_changed = True
                if self._dual_streams and p1:
                    new_s1, promoted_1 = _promote_pending(p1, new_s1, self._slots[1])
                    if promoted_1:
                        any_changed = True
                if self._dual_streams and refined.rec_used:
                    if self._slots[0].updated_at_pc > self._slots[1].updated_at_pc + _STALE_SLOT_AGE_SECONDS:
                        kept_s1 = [it for it, cand_box in raw_s1 if cand_box is not None]
                        if len(kept_s1) != len(new_s1) and (new_s0 or kept_s1):
                            new_s1 = kept_s1
                            any_changed = True
                            if not new_s1:
                                self._slots[1].last_single = None
                                self._slots[1].shadow_active_hit = None
                    elif self._slots[1].updated_at_pc > self._slots[0].updated_at_pc + _STALE_SLOT_AGE_SECONDS:
                        kept_s0 = [it for it, cand_box in raw_s0 if cand_box is not None]
                        if len(kept_s0) != len(new_s0) and (kept_s0 or new_s1):
                            new_s0 = kept_s0
                            any_changed = True
                            if not new_s0:
                                self._slots[0].last_single = None
                                self._slots[0].shadow_active_hit = None

                if not any_changed:
                    return
                self._slots[0].active_items = new_s0
                if self._dual_streams:
                    self._slots[1].active_items = new_s1
                combined_items = [*new_s0, *new_s1]
                if combined_items and combined_items[0].size is not None and combined_items[0].box is not None:
                    self._last_box = (combined_items[0].size, combined_items[0].box)
                self._result = _build_combined_subtitle(combined_items, is_partial=False)

        Thread(
            target=_delayed_relocate,
            name="text-hook-relocate-timer",
            daemon=True,
        ).start()

    def _translate(self):
        try:
            while True:
                with self._condition:
                    while True:
                        self._condition.wait_for(
                            lambda: self._closed or self._has_dirty_slot_locked() or (
                                self._preload_models and self._models is None and not self._has_script_entries()
                            )
                        )
                        if self._closed:
                            return
                        if not self._has_dirty_slot_locked():
                            break
                        wait_remaining = self._next_gather_wait_locked()
                        if wait_remaining <= 0.0:
                            break
                        self._condition.wait(timeout=wait_remaining)
                        if self._closed:
                            return

                    if (
                        not self._has_dirty_slot_locked()
                        and self._preload_models
                        and self._models is None
                        and not self._has_script_entries()
                    ):
                        self._preload_models = False
                        preload = True
                    else:
                        preload = False
                        slot0, slot1 = self._slots
                        dirty_0 = bool(slot0.dirty and slot0.pending_items)
                        dirty_1 = bool(self._dual_streams and slot1.dirty and slot1.pending_items)
                        slot0.dirty = False
                        slot0.gathering = False
                        slot1.dirty = False
                        slot1.gathering = False
                        self._pending = None
                        self._pending_speaker = ""
                        revision = self._revision
                        raw_history = tuple(self._history)
                        rules = self._rules

                        tasks_0 = (
                            [self._make_translate_task_locked(0, turn, raw_history) for turn in slot0.pending_items]
                            if dirty_0
                            else []
                        )
                        retained_0 = () if dirty_0 else tuple(slot0.active_items)

                        tasks_1 = (
                            [self._make_translate_task_locked(1, turn, raw_history) for turn in slot1.pending_items]
                            if dirty_1
                            else []
                        )
                        retained_1 = () if (dirty_1 or not self._dual_streams) else tuple(slot1.active_items)

                        slot0_targets = (
                            tuple(task.turn.text for task in tasks_0)
                            if dirty_0
                            else tuple(it.source for it in retained_0)
                        )
                        slot1_targets = (
                            tuple(task.turn.text for task in tasks_1)
                            if dirty_1
                            else tuple(it.source for it in retained_1)
                        )
                        prior_0, reset_0 = self._advance_widget_display(slot0, tasks_0)
                        prior_1, reset_1 = self._advance_widget_display(slot1, tasks_1)
                        base_targets = (*slot0_targets, *slot1_targets)
                        all_targets = (*base_targets, *(it.source for it in (*prior_0, *prior_1)))
                        new_tasks = [*tasks_0, *tasks_1]
                        secondary_active = self._has_secondary_active_locked()
                        is_single_atri_cache_hit = (
                            self._dialogue is not None
                            and not secondary_active
                            and len(all_targets) == 1
                            and len(new_tasks) == 1
                            and not new_tasks[0].from_script
                            and new_tasks[0].cache_hit
                        )
                        self._active_locate_targets = all_targets
                        models = self._models
                        locate_future = (
                            None if is_single_atri_cache_hit else self._submit_locate()
                        )

                if preload:
                    models = self._ensure_models()
                    if models is None:
                        return
                    with self._condition:
                        if self._closed:
                            return
                    prepare = getattr(models, "prepare", None)
                    if callable(prepare):
                        prepare()
                    continue

                cached_atri_size, cached_atri_box = None, None
                token_count: int | None = None
                batch_latency_ms = 0.0
                emitted_partial = False
                uncached_tasks = [
                    task for task in new_tasks if not task.from_script and not task.cache_hit
                ]

                def _record_call_metrics(src_models):
                    nonlocal token_count, batch_latency_ms
                    raw_tok = getattr(src_models, "last_token_count", None)
                    if isinstance(raw_tok, int) and not isinstance(raw_tok, bool) and raw_tok >= 0:
                        token_count = raw_tok if token_count is None else max(token_count, raw_tok)
                    if (tps := getattr(src_models, "last_tokens_per_second", None)) is not None:
                        self.tokens_per_second = tps
                    lat = getattr(src_models, "last_latency_ms", None)
                    if isinstance(lat, (int, float)) and not isinstance(lat, bool) and lat >= 0:
                        batch_latency_ms += float(lat)
                        self.latency_ms = batch_latency_ms

                if uncached_tasks:
                    perf_on = live_perf.is_enabled()
                    t_translate_start = perf_counter() if perf_on else 0.0
                    t_first_partial = 0.0
                    slot0_len = len(tasks_0) if dirty_0 else len(retained_0)
                    slot_tasks_by_index = (tasks_0, tasks_1)
                    slot_offsets = (0, slot0_len)
                    prior_by_index = (prior_0, prior_1)
                    reset_by_index = (reset_0, reset_1)
                    prior_offsets = (len(base_targets), len(base_targets) + len(prior_0))
                    task_index_map = {
                        id(task): slot_offsets[slot_idx] + rel_idx
                        for slot_idx, tasks_for_slot in enumerate(slot_tasks_by_index)
                        for rel_idx, task in enumerate(tasks_for_slot)
                    }
                    last_partial_key = None

                    def _ready_locate_outcome():
                        if locate_future is None or not locate_future.done():
                            return None
                        try:
                            return self._unpack_locate_result(
                                locate_future.result(), len(all_targets),
                            )
                        except (CancelledError, OSError, RuntimeError, ValueError, Win32Error):
                            return None

                    def _slot_has_confirmed_visible_locked(slot_idx: int, part_outcome: _LocateOutcome | None) -> bool:
                        if part_outcome is None or not part_outcome.frame_captured or not part_outcome.rec_used:
                            return False
                        tasks_for_slot = slot_tasks_by_index[slot_idx]
                        priors_for_slot = prior_by_index[slot_idx]
                        if (len(tasks_for_slot) + len(priors_for_slot)) < 2:
                            return False
                        slot = self._slots[slot_idx]
                        offset = slot_offsets[slot_idx]
                        prior_offset = prior_offsets[slot_idx]
                        slot_reset = reset_by_index[slot_idx]
                        loc_boxes = part_outcome.boxes
                        loc_ocrs = part_outcome.ocr_texts
                        if any(
                            (offset + i) < len(loc_boxes)
                            and loc_boxes[offset + i] is not None
                            and self._task_current(t)
                            for i, t in enumerate(tasks_for_slot)
                        ):
                            return True
                        if any(
                            self._ocr_confirms_item(
                                p_it,
                                loc_boxes[prior_offset + i] if (prior_offset + i) < len(loc_boxes) else None,
                                loc_ocrs[prior_offset + i] if (prior_offset + i) < len(loc_ocrs) else "",
                                reset_group=slot_reset,
                            )
                            and self._widgets.current(p_it.sources)
                            for i, p_it in enumerate(priors_for_slot)
                        ):
                            return True
                        if not slot_reset:
                            prior_ids = {id(p_it) for p_it in priors_for_slot}
                            if any(
                                it.sources
                                and it.box is not None
                                and id(it) not in prior_ids
                                and self._widgets.current(it.sources)
                                for it in slot.active_items
                            ):
                                return True
                        return False

                    def _is_confirmed_hidden(task: _PendingTranslateTask, part_outcome: _LocateOutcome | None) -> bool:
                        if (
                            not task.turn.sources
                            or part_outcome is None
                            or not part_outcome.frame_captured
                            or not part_outcome.rec_used
                        ):
                            return False
                        abs_idx = task_index_map[id(task)]
                        box = part_outcome.boxes[abs_idx] if abs_idx < len(part_outcome.boxes) else None
                        if box is not None:
                            return False
                        with self._condition:
                            return _slot_has_confirmed_visible_locked(task.slot_index, part_outcome)

                    if (
                        locate_future is not None
                        and not locate_future.done()
                        and _LOCATE_PRIORITY_WAIT_SECONDS > 0.0
                        and any(t.turn.sources for t in uncached_tasks)
                        and (len(new_tasks) >= 2 or bool(prior_0) or bool(prior_1))
                    ):
                        wait_futures((locate_future,), timeout=_LOCATE_PRIORITY_WAIT_SECONDS)

                    initial_outcome = _ready_locate_outcome()
                    active_uncached: list[_PendingTranslateTask] = []
                    for task in uncached_tasks:
                        if _is_confirmed_hidden(task, initial_outcome):
                            task.deferred_unlocated = True
                            continue
                        active_uncached.append(task)
                    if initial_outcome is not None and len(active_uncached) >= 2:
                        active_uncached.sort(
                            key=lambda t: (
                                0
                                if (
                                    (abs_i := task_index_map[id(t)]) < len(initial_outcome.boxes)
                                    and initial_outcome.boxes[abs_i] is not None
                                )
                                else 1
                            )
                        )

                else:
                    active_uncached = []

                if active_uncached:
                    if models is None:
                        models = self._ensure_models()
                        if models is None:
                            if locate_future is not None:
                                locate_future.cancel()
                            return

                    def publish_partial(
                        current_task: _PendingTranslateTask,
                        partial_text: str,
                        *,
                        retry: bool | None = None,
                    ) -> None:
                        nonlocal t_first_partial, emitted_partial, last_partial_key
                        if not isinstance(partial_text, str) or not partial_text.strip():
                            return
                        if perf_on and t_first_partial == 0.0:
                            t_first_partial = perf_counter()

                        part_outcome = _ready_locate_outcome()
                        slot_tasks = slot_tasks_by_index[current_task.slot_index]
                        slot_priors = prior_by_index[current_task.slot_index]
                        # Hold multi-widget partials until OCR locate finishes so
                        # hidden offscreen siblings cannot flash at the fallback box.
                        if (
                            (len(slot_tasks) >= 2 or bool(slot_priors))
                            and current_task.turn.sources
                            and locate_future is not None
                            and part_outcome is None
                        ):
                            return

                        loc_size = part_outcome.size if part_outcome is not None else None
                        loc_boxes = part_outcome.boxes if part_outcome is not None else ()
                        loc_ocrs = part_outcome.ocr_texts if part_outcome is not None else ()
                        can_split_hidden = (
                            part_outcome is not None
                            and part_outcome.frame_captured
                            and part_outcome.rec_used
                        )
                        atri_fallback = (
                            self._cached_dialogue_box()
                            if (
                                len(new_tasks) == 1
                                and loc_size is None
                                and self._dialogue is not None
                                and not secondary_active
                            )
                            else None
                        )

                        with self._condition:
                            if self._closed or revision != self._revision:
                                return
                            if not self._task_current(current_task):
                                return
                            if retry is not None and (
                                not any(item is current_task for item in self._inflight_tasks)
                                or current_task.retrying != retry
                            ):
                                return

                            partial_items: list[_ActiveSlotItem] = []
                            current_included = False
                            has_new_item = False
                            for slot_idx, slot in enumerate(self._slots):
                                if slot_idx == 1 and not self._dual_streams:
                                    continue
                                tasks_for_slot = slot_tasks_by_index[slot_idx]
                                if not tasks_for_slot:
                                    partial_items.extend(slot.active_items)
                                    continue
                                offset = slot_offsets[slot_idx]
                                priors_for_slot = prior_by_index[slot_idx]
                                prior_offset = prior_offsets[slot_idx]
                                slot_reset = reset_by_index[slot_idx]
                                slot_has_located = _slot_has_confirmed_visible_locked(slot_idx, part_outcome)
                                slot_new_items: list[_ActiveSlotItem] = []
                                for rel_idx, item_task in enumerate(tasks_for_slot):
                                    if item_task.deferred_unlocated or not self._task_current(item_task):
                                        continue
                                    tr = partial_text if item_task is current_task else (item_task.translated or "")
                                    if not isinstance(tr, str) or not tr.strip():
                                        continue
                                    idx = offset + rel_idx
                                    box = loc_boxes[idx] if idx < len(loc_boxes) else None
                                    size = loc_size
                                    if atri_fallback is not None and item_task is current_task and size is None:
                                        size, box = atri_fallback
                                    if slot_has_located and box is None and item_task.turn.sources:
                                        continue
                                    if item_task is current_task:
                                        current_included = True
                                    slot_new_items.append(
                                        _ActiveSlotItem(
                                            completeness=item_task.turn.completeness,
                                            sources=item_task.turn.sources,
                                            source=item_task.turn.text,
                                            speaker=item_task.turn.speaker,
                                            translation=tr,
                                            canon_key="",
                                            size=size,
                                            box=box,
                                        )
                                    )
                                if slot_new_items:
                                    has_new_item = True
                                occupied_boxes = {it.box for it in slot_new_items if it.box is not None}
                                if slot_reset:
                                    surviving_partials = []
                                    if can_split_hidden:
                                        prior_idx_by_id = {id(p_it): p_i for p_i, p_it in enumerate(priors_for_slot)}
                                        for it in slot.active_items:
                                            if not it.sources or not self._widgets.current(it.sources):
                                                continue
                                            p_i = prior_idx_by_id.get(id(it))
                                            if p_i is None:
                                                continue
                                            p_abs = prior_offset + p_i
                                            p_box = loc_boxes[p_abs] if p_abs < len(loc_boxes) else None
                                            p_ocr = loc_ocrs[p_abs] if p_abs < len(loc_ocrs) else ""
                                            if (
                                                self._ocr_confirms_item(it, p_box, p_ocr, reset_group=True)
                                                and p_box not in occupied_boxes
                                            ):
                                                surviving_partials.append(replace(it, size=loc_size, box=p_box))
                                else:
                                    surviving_partials = [
                                        it for it in slot.active_items
                                        if it.sources and (not slot_has_located or it.box is not None)
                                    ]
                                partial_items.extend(sorted(
                                    [*surviving_partials, *slot_new_items],
                                    key=self._widget_order,
                                ))

                            if not has_new_item or not partial_items:
                                return
                            partial_key = tuple(
                                (it.source, it.translation, it.size, it.box) for it in partial_items
                            )
                            if not current_included and partial_key == last_partial_key:
                                return
                            last_partial_key = partial_key

                            first_partial = partial_items[0]
                            if first_partial.size is not None and first_partial.box is not None:
                                self._last_box = (first_partial.size, first_partial.box)
                            self._result = _build_combined_subtitle(
                                partial_items, is_partial=True,
                            )
                            emitted_partial = True

                    # Freeze the request and attempt. The worker loop reuses its
                    # local variables while a previous callback may still exist.
                    def bind_partial(task, *, retry, has_after_ellipsis: bool):
                        def emit(partial_text: str) -> None:
                            with self._condition:
                                if not any(item is task for item in self._inflight_tasks) or task.retrying != retry:
                                    self._trace.record("stale_partial")
                                    return
                            if not isinstance(partial_text, str):
                                return
                            if (retry or has_after_ellipsis) and not _has_alnum_content(partial_text):
                                return
                            publish_partial(
                                task,
                                _prepend_ellipsis_to_translation(partial_text) if retry else partial_text,
                                retry=retry,
                            )
                        return emit

                    try:
                        if len(new_tasks) == 1 and len(active_uncached) == 1:
                            single_task = active_uncached[0]
                            text = single_task.turn.text
                            speaker = single_task.turn.speaker
                            history = single_task.history
                            stripped_ellipsis_source = _strip_leading_ellipsis(text)
                            has_substantive_after_ellipsis = (
                                stripped_ellipsis_source != text
                                and sum(ch.isalnum() for ch in stripped_ellipsis_source) >= 2
                            )

                            with self._track_inflight(models, revision, active_uncached):
                                if self._contextual:
                                    call_kwargs = {}
                                    if getattr(models, "supports_streaming", False) is True:
                                        call_kwargs = _supported_kwargs(
                                            models.translate_contextual,
                                            on_partial=bind_partial(
                                                single_task,
                                                retry=False,
                                                has_after_ellipsis=has_substantive_after_ellipsis,
                                            ),
                                        )
                                    self._trace.record("model_call")
                                    with self._track_active_task(revision, single_task):
                                        out_text = models.translate_contextual(
                                            text, role="dialogue", rules=rules, speaker=speaker, history=history,
                                            **call_kwargs,
                                        )
                                    _record_call_metrics(models)
                                    if (
                                        has_substantive_after_ellipsis
                                        and isinstance(out_text, str)
                                        and not _has_alnum_content(out_text)
                                        and self._can_retry(revision, single_task)
                                    ):
                                        with self._condition:
                                            single_task.retrying = True
                                        retry_kwargs = {}
                                        if getattr(models, "supports_streaming", False) is True:
                                            retry_kwargs = _supported_kwargs(
                                                models.translate_contextual,
                                                on_partial=bind_partial(
                                                    single_task,
                                                    retry=True,
                                                    has_after_ellipsis=has_substantive_after_ellipsis,
                                                ),
                                            )
                                        self._trace.record("retry")
                                        with self._track_active_task(revision, single_task):
                                            retried = models.translate_contextual(
                                                stripped_ellipsis_source,
                                                role="dialogue",
                                                rules=rules,
                                                speaker=speaker,
                                                history=history,
                                                **retry_kwargs,
                                            )
                                        _record_call_metrics(models)
                                        if _has_alnum_content(retried):
                                            out_text = _prepend_ellipsis_to_translation(retried)
                                else:
                                    self._trace.record("model_call")
                                    out_text = models.translate([text])[0]
                                    _record_call_metrics(models)
                                    if (
                                        has_substantive_after_ellipsis
                                        and isinstance(out_text, str)
                                        and not _has_alnum_content(out_text)
                                        and self._can_retry(revision, single_task)
                                    ):
                                        self._trace.record("retry")
                                        retried = models.translate([stripped_ellipsis_source])[0]
                                        _record_call_metrics(models)
                                        if _has_alnum_content(retried):
                                            out_text = _prepend_ellipsis_to_translation(retried)
                                single_task.translated = out_text
                        else:
                            with self._track_inflight(models, revision, active_uncached):
                                if self._contextual:
                                    can_stream = getattr(models, "supports_streaming", False) is True
                                    first_task = active_uncached[0]
                                    batched_done = False
                                    all_active_located_or_choice = (
                                        all(t.turn.role == "choice" for t in active_uncached)
                                        or locate_future is None
                                        or (
                                            initial_outcome is not None
                                            and initial_outcome.frame_captured
                                            and all(
                                                (abs_i := task_index_map[id(t)]) < len(initial_outcome.boxes)
                                                and initial_outcome.boxes[abs_i] is not None
                                                for t in active_uncached
                                            )
                                        )
                                    )
                                    if (
                                        getattr(models, "supports_contextual_batch", False) is True
                                        and callable(getattr(models, "translate_contextual_batch", None))
                                        and len(active_uncached) >= 2
                                        and all_active_located_or_choice
                                        and len({t.cache_key for t in active_uncached}) == len(active_uncached)
                                        and all(
                                            t.turn.speaker == first_task.turn.speaker
                                            and t.history == first_task.history
                                            and _strip_leading_ellipsis(t.turn.text) == t.turn.text
                                            for t in active_uncached
                                        )
                                        and can_batch_choices([t.turn.text for t in active_uncached])
                                    ):
                                        partial_cbs = (
                                            [
                                                bind_partial(t, retry=False, has_after_ellipsis=False)
                                                for t in active_uncached
                                            ]
                                            if can_stream
                                            else None
                                        )
                                        batch_kwargs = (
                                            _supported_kwargs(
                                                models.translate_contextual_batch,
                                                on_partial=lambda idx, txt: (
                                                    partial_cbs[idx](txt)
                                                    if 0 <= idx < len(partial_cbs)
                                                    else None
                                                ),
                                            )
                                            if partial_cbs is not None
                                            else {}
                                        )
                                        try:
                                            self._trace.record("model_call")
                                            batch_outs = models.translate_contextual_batch(
                                                [t.turn.text for t in active_uncached],
                                                role="dialogue",
                                                rules=rules,
                                                speaker=first_task.turn.speaker,
                                                history=first_task.history,
                                                **batch_kwargs,
                                            )
                                            if len(batch_outs) == len(active_uncached):
                                                for task, out_text in zip(active_uncached, batch_outs, strict=True):
                                                    task.translated = out_text
                                                _record_call_metrics(models)
                                                batched_done = True
                                        except RecoverableLiveModelError:
                                            self._trace.record("recoverable_item")

                                    if not batched_done:
                                        batch_cache: dict[object, str] = {}
                                        for task_idx, task in enumerate(active_uncached):
                                            with self._condition:
                                                if revision != self._revision or not self._task_current(task):
                                                    continue
                                            if _is_confirmed_hidden(task, _ready_locate_outcome()):
                                                task.deferred_unlocated = True
                                                continue
                                            if task.cache_key in batch_cache:
                                                task.translated = batch_cache[task.cache_key]
                                                task.cache_hit = True
                                                continue
                                            stripped_src = _strip_leading_ellipsis(task.turn.text)
                                            has_after_ellipsis = (
                                                stripped_src != task.turn.text
                                                and sum(ch.isalnum() for ch in stripped_src) >= 2
                                            )
                                            call_kwargs = (
                                                _supported_kwargs(
                                                    models.translate_contextual,
                                                    on_partial=bind_partial(
                                                        task,
                                                        retry=False,
                                                        has_after_ellipsis=has_after_ellipsis,
                                                    ),
                                                )
                                                if can_stream
                                                else {}
                                            )
                                            try:
                                                self._trace.record("model_call")
                                                with self._track_active_task(revision, task):
                                                    out_text = models.translate_contextual(
                                                        task.turn.text,
                                                        role="dialogue",
                                                        rules=rules,
                                                        speaker=task.turn.speaker,
                                                        history=task.history,
                                                        **call_kwargs,
                                                    )
                                                _record_call_metrics(models)
                                                if (
                                                    has_after_ellipsis
                                                    and isinstance(out_text, str)
                                                    and not _has_alnum_content(out_text)
                                                    and self._can_retry(revision, task)
                                                ):
                                                    with self._condition:
                                                        task.retrying = True
                                                    retry_kwargs = (
                                                        _supported_kwargs(
                                                            models.translate_contextual,
                                                            on_partial=bind_partial(
                                                                task,
                                                                retry=True,
                                                                has_after_ellipsis=has_after_ellipsis,
                                                            ),
                                                        )
                                                        if can_stream
                                                        else {}
                                                    )
                                                    self._trace.record("retry")
                                                    with self._track_active_task(revision, task):
                                                        retried = models.translate_contextual(
                                                            stripped_src,
                                                            role="dialogue",
                                                            rules=rules,
                                                            speaker=task.turn.speaker,
                                                            history=task.history,
                                                            **retry_kwargs,
                                                        )
                                                    _record_call_metrics(models)
                                                    if _has_alnum_content(retried):
                                                        out_text = _prepend_ellipsis_to_translation(retried)
                                            except RecoverableLiveModelError:
                                                # Contextual calls are independent even in a shared visual batch.
                                                self._trace.record("recoverable_item")
                                                continue
                                            task.translated = out_text
                                            if (
                                                isinstance(out_text, str)
                                                and out_text.strip()
                                                and assess_translation(task.turn.text, out_text).accepted
                                            ):
                                                batch_cache[task.cache_key] = out_text
                                                if can_stream and task_idx + 1 < len(active_uncached):
                                                    publish_partial(task, out_text)
                                else:
                                    self._trace.record("model_call")
                                    batch_outputs = models.translate([task.turn.text for task in active_uncached])
                                    if len(batch_outputs) != len(active_uncached):
                                        raise RecoverableLiveModelError("Mismatched Text Hook batch length")
                                    _record_call_metrics(models)
                                    for task, out_text in zip(active_uncached, batch_outputs):
                                        stripped_src = _strip_leading_ellipsis(task.turn.text)
                                        has_after_ellipsis = (
                                            stripped_src != task.turn.text
                                            and sum(ch.isalnum() for ch in stripped_src) >= 2
                                        )
                                        if (
                                            has_after_ellipsis
                                            and isinstance(out_text, str)
                                            and not _has_alnum_content(out_text)
                                            and self._can_retry(revision, task)
                                        ):
                                            self._trace.record("retry")
                                            retried = models.translate([stripped_src])[0]
                                            _record_call_metrics(models)
                                            if _has_alnum_content(retried):
                                                out_text = _prepend_ellipsis_to_translation(retried)
                                        task.translated = out_text
                    except LiveRequestCancelled:
                        self._abort_inflight_turn(
                            revision,
                            locate_future,
                            restore_dirty_0=dirty_0,
                            restore_dirty_1=dirty_1,
                        )
                        continue
                    except RecoverableLiveModelError as error:
                        self._trace.record("recoverable_batch")
                        _LOG.warning("Skipping text hook line after recoverable translation error: %s", error)
                        if locate_future is not None:
                            locate_future.cancel()
                        with self._condition:
                            if not self._closed and revision == self._revision:
                                was_partial = emitted_partial or (
                                    self._result is not None and self._result.is_partial
                                )
                                for slot, tasks in zip(self._slots, (tasks_0, tasks_1)):
                                    if tasks:
                                        self._finish_slot_tasks(slot, tasks, [], perf_counter())
                                        if not slot.dirty:
                                            slot.last_single = None
                                            slot.shadow_active_hit = None
                                surviving = [
                                    *self._slots[0].active_items,
                                    *(self._slots[1].active_items if self._dual_streams else ()),
                                ]
                                if surviving:
                                    self._result = _build_combined_subtitle(surviving, is_partial=False)
                                else:
                                    self._result = None
                                    if was_partial:
                                        self._revision += 1
                        continue

                    if perf_on:
                        t_end = perf_counter()
                        live_perf.record(
                            "text_hook_translate",
                            contextual=self._contextual,
                            chars_in=sum(len(t.turn.text) for t in active_uncached),
                            chars_out=sum(len(t.translated or "") for t in active_uncached),
                            ttft_ms=round((t_first_partial - t_translate_start) * 1000, 2) if t_first_partial else None,
                            total_ms=round((t_end - t_translate_start) * 1000, 2),
                            tokens=token_count or 0,
                        )
                elif not uncached_tasks and is_single_atri_cache_hit:
                    cached_atri_size, cached_atri_box = self._cached_dialogue_box()

                with self._condition:
                    if self._closed:
                        if locate_future is not None:
                            locate_future.cancel()
                        return
                    if revision != self._revision:
                        if locate_future is not None:
                            locate_future.cancel()
                        if dirty_0 and not self._slots[0].dirty and self._slots[0].pending_items:
                            self._slots[0].dirty = True
                            self._slots[0].gathering = False
                        if (
                            dirty_1
                            and self._dual_streams
                            and not self._slots[1].dirty
                            and self._slots[1].pending_items
                        ):
                            self._slots[1].dirty = True
                            self._slots[1].gathering = False
                        continue
                    if is_single_atri_cache_hit and cached_atri_size is None:
                        self._active_locate_targets = all_targets
                        locate_future = self._submit_locate()

                outcome: _LocateOutcome | None = None
                if locate_future is not None:
                    try:
                        outcome = self._unpack_locate_result(locate_future.result(), len(all_targets))
                    except (CancelledError, OSError, RuntimeError, ValueError, Win32Error):
                        outcome = None
                elif is_single_atri_cache_hit and cached_atri_size is not None:
                    outcome = _LocateOutcome(
                        size=cached_atri_size,
                        boxes=(cached_atri_box,),
                        ocr_texts=("",),
                        rec_used=False,
                        frame_captured=True,
                        is_legacy_atri=True,
                    )

                needs_relocate = False
                with self._condition:
                    if not self._closed and revision == self._revision:
                        if not any(self._task_current(task) for task in new_tasks):
                            self._trace.record("stale_batch")
                            continue
                        now_pc = perf_counter()
                        visible_tasks_0 = [t for t in tasks_0 if not t.deferred_unlocated]
                        for task in new_tasks:
                            if task.deferred_unlocated:
                                task.translated = ""
                                continue
                            current = self._task_current(task)
                            decision = _decide_hook_result(
                                task, current=current, single_context=self._contextual and len(visible_tasks_0) == 1,
                            )
                            if not decision.publish:
                                self._trace.record("invalid_result" if current else "stale_result")
                                task.translated = ""
                                continue
                            task.record_history = decision.history
                            if decision.cache:
                                self._trace.record("cache_write")
                                remember_translation(self._cache, task.cache_key, task.translated)

                        loc_size = outcome.size if outcome is not None else None
                        loc_boxes = outcome.boxes if outcome is not None else ()
                        loc_ocrs = outcome.ocr_texts if outcome is not None else ()
                        slot0_len = len(tasks_0) if dirty_0 else len(retained_0)

                        if dirty_0:
                            next_slot0: list[_ActiveSlotItem] = []
                            deferred_slot0: list[_ActiveSlotItem] = []
                            for idx, task in enumerate(tasks_0):
                                b = loc_boxes[idx] if idx < len(loc_boxes) else None
                                ocr_t = loc_ocrs[idx] if idx < len(loc_ocrs) else ""
                                if task.deferred_unlocated:
                                    if (
                                        self._task_current(task)
                                        and task.turn.sources
                                        and task.turn.sources not in self._slots[0].relocated_sources
                                    ):
                                        deferred_slot0.append(
                                            _ActiveSlotItem(
                                                source=task.turn.text,
                                                completeness=task.turn.completeness,
                                                speaker_evidence=task.turn.speaker_evidence,
                                                cache_key=task.cache_key,
                                                sources=task.turn.sources,
                                                role=task.turn.role,
                                                turn_id=task.turn.turn_id,
                                                speaker=task.turn.speaker,
                                                translation="",
                                                canon_key=canonical_live_key(task.turn.text),
                                                size=loc_size,
                                                box=None,
                                                matched_ocr="",
                                            )
                                        )
                                    continue
                                tr = task.translated or ""
                                if not tr.strip():
                                    continue
                                next_slot0.append(
                                    _ActiveSlotItem(
                                        source=task.turn.text,
                                        completeness=task.turn.completeness,
                                        speaker_evidence=task.turn.speaker_evidence,
                                        cache_key=task.cache_key,
                                        sources=task.turn.sources,
                                        role=task.turn.role,
                                        turn_id=task.turn.turn_id,
                                        speaker=task.turn.speaker,
                                        translation=tr,
                                        canon_key=canonical_live_key(task.turn.text),
                                        size=loc_size,
                                        box=b,
                                        matched_ocr=ocr_t,
                                    )
                                )
                            self._reconcile_slot_survivors(
                                self._slots[0], prior_0, reset_0, outcome, len(base_targets), next_slot0,
                            )
                            next_slot0 = self._split_unlocated_siblings(
                                self._slots[0], next_slot0, outcome, deferred=deferred_slot0,
                            )
                            self._finish_slot_tasks(self._slots[0], tasks_0, next_slot0, now_pc)
                        else:
                            updated_ret0: list[_ActiveSlotItem] = []
                            for idx, it in enumerate(retained_0):
                                if outcome is not None and outcome.frame_captured:
                                    b = loc_boxes[idx] if idx < len(loc_boxes) else None
                                    ocr_t = loc_ocrs[idx] if idx < len(loc_ocrs) else ""
                                    updated_ret0.append(
                                        replace(it, size=loc_size, box=b, matched_ocr=ocr_t),
                                    )
                                else:
                                    updated_ret0.append(it)
                            if (
                                dirty_1
                                and outcome is not None
                                and outcome.rec_used
                                and self._slots[0].updated_at_pc < now_pc - _STALE_SLOT_AGE_SECONDS
                            ):
                                updated_ret0 = [it for it in updated_ret0 if it.box is not None]
                                if not updated_ret0:
                                    self._slots[0].last_single = None
                                    self._slots[0].shadow_active_hit = None
                            self._slots[0].active_items = [it for it in updated_ret0 if self._widgets.current(it.sources)]

                        if self._dual_streams:
                            if dirty_1:
                                next_slot1: list[_ActiveSlotItem] = []
                                deferred_slot1: list[_ActiveSlotItem] = []
                                for rel_idx, task in enumerate(tasks_1):
                                    idx = slot0_len + rel_idx
                                    b = loc_boxes[idx] if idx < len(loc_boxes) else None
                                    ocr_t = loc_ocrs[idx] if idx < len(loc_ocrs) else ""
                                    if task.deferred_unlocated:
                                        if (
                                            self._task_current(task)
                                            and task.turn.sources
                                            and task.turn.sources not in self._slots[1].relocated_sources
                                        ):
                                            deferred_slot1.append(
                                                _ActiveSlotItem(
                                                    source=task.turn.text,
                                                    completeness=task.turn.completeness,
                                                    speaker_evidence=task.turn.speaker_evidence,
                                                    cache_key=task.cache_key,
                                                    sources=task.turn.sources,
                                                    role=task.turn.role,
                                                    turn_id=task.turn.turn_id,
                                                    speaker="",
                                                    translation="",
                                                    canon_key=canonical_live_key(task.turn.text),
                                                    size=loc_size,
                                                    box=None,
                                                    matched_ocr="",
                                                )
                                            )
                                        continue
                                    tr = task.translated or ""
                                    if not tr.strip():
                                        continue
                                    next_slot1.append(
                                        _ActiveSlotItem(
                                            source=task.turn.text,
                                            completeness=task.turn.completeness,
                                            speaker_evidence=task.turn.speaker_evidence,
                                            cache_key=task.cache_key,
                                            sources=task.turn.sources,
                                            role=task.turn.role,
                                            turn_id=task.turn.turn_id,
                                            speaker="",
                                            translation=tr,
                                            canon_key=canonical_live_key(task.turn.text),
                                            size=loc_size,
                                            box=b,
                                            matched_ocr=ocr_t,
                                        )
                                    )
                                self._reconcile_slot_survivors(
                                    self._slots[1], prior_1, reset_1, outcome, len(base_targets) + len(prior_0), next_slot1,
                                )
                                next_slot1 = self._split_unlocated_siblings(
                                    self._slots[1], next_slot1, outcome, deferred=deferred_slot1,
                                )
                                self._finish_slot_tasks(self._slots[1], tasks_1, next_slot1, now_pc)
                            else:
                                updated_ret1: list[_ActiveSlotItem] = []
                                for rel_idx, it in enumerate(retained_1):
                                    idx = slot0_len + rel_idx
                                    if outcome is not None and outcome.frame_captured:
                                        b = loc_boxes[idx] if idx < len(loc_boxes) else None
                                        ocr_t = loc_ocrs[idx] if idx < len(loc_ocrs) else ""
                                        updated_ret1.append(
                                            replace(it, size=loc_size, box=b, matched_ocr=ocr_t),
                                        )
                                    else:
                                        updated_ret1.append(it)
                                if (
                                    dirty_0
                                    and outcome is not None
                                    and outcome.rec_used
                                    and self._slots[1].updated_at_pc < now_pc - _STALE_SLOT_AGE_SECONDS
                                ):
                                    updated_ret1 = [it for it in updated_ret1 if it.box is not None]
                                    if not updated_ret1:
                                        self._slots[1].last_single = None
                                        self._slots[1].shadow_active_hit = None
                                self._slots[1].active_items = [it for it in updated_ret1 if self._widgets.current(it.sources)]

                        if visible_tasks_0 and visible_tasks_0[0].record_history:
                            t0 = visible_tasks_0[0]
                            entry = (t0.turn.speaker, t0.turn.text, t0.translated)
                            previous_source = t0.redraw_of.source if t0.redraw_of else t0.turn.text
                            if self._history and self._history[-1][:2] == (t0.turn.speaker, previous_source):
                                self._history[-1] = entry
                            else:
                                self._trace.record("history_append")
                                self._history.append(entry)
                            self._published_revision = revision

                        combined_active = [
                            *self._slots[0].active_items,
                            *(self._slots[1].active_items if self._dual_streams else ()),
                        ]
                        if combined_active:
                            self._trace.record("published")
                            first_active = combined_active[0]
                            if first_active.size is not None and first_active.box is not None:
                                self._last_box = (first_active.size, first_active.box)
                            self._result = _build_combined_subtitle(combined_active, is_partial=False)
                            if (
                                outcome is not None
                                and not outcome.is_legacy_atri
                                and outcome.frame_captured
                            ):
                                if (
                                    self._slots[0].pending_relocate_items
                                    or (self._dual_streams and self._slots[1].pending_relocate_items)
                                ):
                                    needs_relocate = True
                                for it in combined_active:
                                    if it.box is None or _is_partial_typewriter_ocr(it.source, it.matched_ocr):
                                        needs_relocate = True
                                        break
                                if (
                                    not needs_relocate
                                    and self._dual_streams
                                    and outcome.rec_used
                                    and (
                                        (
                                            dirty_0
                                            and not dirty_1
                                            and self._slots[1].active_items
                                            and self._slots[1].updated_at_pc < now_pc - _STALE_SLOT_AGE_SECONDS
                                        )
                                        or (
                                            dirty_1
                                            and not dirty_0
                                            and self._slots[0].active_items
                                            and self._slots[0].updated_at_pc < now_pc - _STALE_SLOT_AGE_SECONDS
                                        )
                                    )
                                ):
                                    needs_relocate = True
                        elif emitted_partial or self._result is not None:
                            self._result = None
                            self._layout_revision += 1
                        if token_count is not None:
                            self.token_count = token_count

                if needs_relocate:
                    self._schedule_relocate_timer(revision)
        except (OSError, RuntimeError, ValueError) as error:
            self._fail(error)

    def _reset_capture(self):
        with self._condition:
            self._anchor_matcher = None
            self._capture_generation += 1
            self._anchor_batch = None
            capture_stack, self._capture_stack = self._capture_stack, None
            self._capture = None
            self._last_capture_frame = None
            self._last_detection = None
        if capture_stack is not None:
            with suppress(Exception):
                capture_stack.close()

    def _ensure_capture(self):
        with self._condition:
            if self._closed or self._stop.is_set():
                return None, False
            if self._capture is not None:
                return self._capture, True
        stack = ExitStack()
        try:
            capture = stack.enter_context(open_window_capture(self._target.hwnd))
        except Exception:
            with suppress(Exception):
                stack.close()
            raise
        with self._condition:
            if self._closed or self._stop.is_set():
                discard = stack
                capture = None
            elif self._capture is None:
                self._capture_stack = stack
                self._capture = capture
                discard = None
            else:
                capture = self._capture
                discard = stack
        if discard is not None:
            with suppress(Exception):
                discard.close()
        return capture, False

    def _grab_dialogue_frame(self):
        for attempt in range(2):
            was_existing = False
            try:
                region = self._target.bounds()
                if (
                    not isinstance(region, (tuple, list))
                    or len(region) != 4
                    or not all(isinstance(v, int) and not isinstance(v, bool) for v in region)
                    or region[2] <= 0
                    or region[3] <= 0
                    or self._stop.is_set()
                ):
                    return None, None
                capture, was_existing = self._ensure_capture()
                if capture is None or self._stop.is_set():
                    return None, None
                with self._condition:
                    previous_frame = self._last_capture_frame
                frame = capture.grab(region)
                deadline = monotonic() + _CAPTURE_POLL_TIMEOUT_SECONDS
                polls = 0
                # Only reuse the snapshot after the final poll. An initially
                # identical frame may be followed by new text during the wait.
                same = frame is not None and previous_frame is not None and np.array_equal(frame, previous_frame)
                while not self._stop.is_set() and polls < _MAX_CAPTURE_POLLS and (frame is None or same):
                    remaining = deadline - monotonic()
                    if remaining <= 0 or self._stop.wait(min(_CAPTURE_POLL_STEP_SECONDS, remaining)):
                        break
                    polls += 1
                    current = capture.grab(region)
                    if current is not None:
                        frame = current
                        same = previous_frame is not None and np.array_equal(frame, previous_frame)
                if (frame is None and not self._stop.is_set() and previous_frame is not None
                        and getattr(previous_frame, "shape", None) is not None
                        and previous_frame.shape[:2] == (region[3], region[2])):
                    return previous_frame, region
                if frame is None or self._stop.is_set():
                    return None, None
                if same:
                    return previous_frame, region
                snapshot = frame.copy()
                if isinstance(snapshot, np.ndarray):
                    snapshot.setflags(write=False)
                with self._condition:
                    # OCR discovery can also advance the capture while we wait.
                    if (not self._closed and capture is self._capture
                            and previous_frame is self._last_capture_frame):
                        self._last_capture_frame = snapshot
                        self._last_detection = None
                return snapshot, region
            except (OSError, RuntimeError, TypeError, ValueError, Win32Error) as error:
                if not self._stop.is_set():
                    _LOG.warning("Text hook window capture failed: %s", error)
                self._reset_capture()
                if not was_existing or self._stop.is_set() or attempt > 0:
                    return None, None
        return None, None

    def _run_detector(self, image):
        try:
            detector = self._ensure_detector()
            if detector is None:
                return None
            size = self._detector_size
            scope_fn = getattr(detector, "ocr_worker_scope", None)
            with self._condition:
                revision = self._revision
                # Only the independent full snapshot can match by identity.
                # Cropped legacy inputs always take the normal detector path.
                eligible = image is self._last_capture_frame and callable(scope_fn)
                cached = self._last_detection if eligible else None
            if cached is not None:
                worker, model, rows = cached
                if model == size and worker is scope_fn():
                    with self._condition:
                        if (not self._closed and revision == self._revision
                                and cached is self._last_detection and detector is self._detector):
                            return list(rows)
            boxes = detector.detect_text(image, size=size)
            worker = scope_fn() if eligible else None
            with self._condition:
                self._detector_errors = 0
                self._detector_retry_at = 0.0
                if (eligible and not self._closed and revision == self._revision
                        and image is self._last_capture_frame and detector is self._detector):
                    self._last_detection = (
                        (worker, size, tuple(boxes))
                        if worker is not None and isinstance(boxes, (list, tuple)) else None
                    )
            return boxes if isinstance(boxes, (list, tuple)) else []
        except (OSError, RuntimeError, ValueError, Win32Error) as error:
            with self._condition:
                if self._closed:
                    return None
                failed_detector, self._detector = self._detector, None
                self._last_detection = None
                self._detector_errors += 1
                if self._detector_errors >= _MAX_DETECTOR_ERRORS:
                    self._detector_factory = None
                else:
                    self._detector_retry_at = monotonic() + _DETECTOR_COOLDOWN_SECONDS
            _LOG.warning("Text hook dialogue detection failed: %s", error)
            if failed_detector is not None:
                Thread(target=failed_detector.close, daemon=False).start()
            return None

    def _run_anchor_recognizer(self, frame, flat_boxes: list[Box], revision) -> list[str] | None:
        if not flat_boxes:
            return []
        try:
            anchor_rec = self._ensure_anchor_rec()
            if anchor_rec is None:
                return None
            recognize_fn = getattr(anchor_rec, "recognize_boxes", None)
            if not callable(recognize_fn):
                return None
            # The locate executor is serial. Never hold the session lock during
            # pixel comparisons or worker I/O. A clear can race either operation.
            with self._condition:
                previous, self._anchor_batch = self._anchor_batch, None
            scope_fn = getattr(anchor_rec, "recognition_cache_scope", None)
            crops = ()
            if callable(scope_fn):
                boxes, crops = _AnchorBatch.regions(frame, flat_boxes)
                if crops and previous is not None and previous.matches(scope_fn(), frame, boxes, crops):
                    with self._condition:
                        if (not self._closed and anchor_rec is self._anchor_rec
                                and revision == (self._revision, self._capture_generation)):
                            self._anchor_batch = previous
                            return list(previous.lines)
            del previous
            rec_lines = recognize_fn(frame, flat_boxes)
            valid = isinstance(rec_lines, (list, tuple)) and len(rec_lines) == len(flat_boxes)
            batch = None
            if crops and valid and all(isinstance(line, str) for line in rec_lines):
                scope = scope_fn()
                if scope is not None:
                    try:
                        pixels = tuple(crop.copy() for crop in crops)
                        batch = _AnchorBatch(scope, frame.shape, boxes, pixels, tuple(rec_lines))
                    except MemoryError:
                        pass  # Optional storage must never discard successful OCR.
            with self._condition:
                self._anchor_rec_errors = 0
                self._anchor_rec_retry_at = 0.0
                if (not self._closed and anchor_rec is self._anchor_rec
                        and revision == (self._revision, self._capture_generation)):
                    self._anchor_batch = batch
            if valid:
                return [s if isinstance(s, str) else "" for s in rec_lines]
            return None
        except (OSError, RuntimeError, ValueError, Win32Error) as error:
            with self._condition:
                if self._closed:
                    return None
                failed_rec, self._anchor_rec = self._anchor_rec, None
                self._anchor_batch = None
                self._anchor_rec_errors += 1
                if self._anchor_rec_errors >= _MAX_DETECTOR_ERRORS:
                    self._anchor_rec_disabled = True
                else:
                    self._anchor_rec_retry_at = monotonic() + _DETECTOR_COOLDOWN_SECONDS
            _LOG.warning("Text hook anchor recognition failed: %s", error)
            if failed_rec is not None:
                Thread(target=failed_rec.close, daemon=False).start()
            return None

    def _locate_dialogue(self):
        outcome = self._locate_subtitles(self._active_locate_targets or ("",))
        first_box = outcome.boxes[0] if outcome.boxes else None
        return outcome.size, first_box

    def _locate_subtitles(self, target_texts: tuple[str, ...]) -> _LocateOutcome:
        target_count = len(target_texts)
        empty = _LocateOutcome(None, (None,) * target_count, ("",) * target_count, False, False)
        with self._condition:
            revision = self._revision, self._capture_generation
            if (
                self._closed
                or not self._should_locate()
                or monotonic() < self._detector_retry_at
            ):
                return empty
            # A late locate may finish against its old matcher after a clear.
            if self._anchor_matcher is None:
                self._anchor_matcher = _AnchorMatcher()
            match_anchor = self._anchor_matcher.score
            use_legacy_atri = (
                self._dialogue is not None
                and not self._has_secondary_active_locked()
                and target_count <= 1
            )

        frame, region = self._grab_dialogue_frame()
        if frame is None or region is None or self._stop.is_set() or getattr(frame, "size", 0) == 0:
            return empty

        if use_legacy_atri:
            h = frame.shape[0]
            y0 = int(h * 0.55)
            y1 = min(h, int(h * 0.95))
            if y1 > y0:
                cropped = np.ascontiguousarray(frame[y0:y1, :])
            else:
                y0 = 0
                cropped = frame
            boxes = self._run_detector(cropped)
            if boxes is None:
                return _LocateOutcome(
                    None, (None,) * target_count, ("",) * target_count, False, False, is_legacy_atri=True,
                )
            restored = [
                ((left, top + y0, right, bottom + y0), score)
                for (left, top, right, bottom), score in boxes
            ]
            size = region[2:]
            box = dialogue_box(restored, *size)
            if box is not None or self._ocr_probe_factory is None:
                return _LocateOutcome(
                    size,
                    (box,) if target_count else (),
                    ("",) * target_count,
                    False,
                    True,
                    is_legacy_atri=True,
                )

        raw_detections = self._run_detector(frame)
        if raw_detections is None:
            return empty

        width, height = size = region[2:]
        if target_count == 0:
            return _LocateOutcome(size, (), (), False, True)

        frame_shape = getattr(frame, "shape", None)
        bound_w = (
            min(width, int(frame_shape[1]))
            if isinstance(frame_shape, tuple) and len(frame_shape) >= 2
            else width
        )
        bound_h = (
            min(height, int(frame_shape[0]))
            if isinstance(frame_shape, tuple) and len(frame_shape) >= 2
            else height
        )
        filtered: list[tuple[Box, float]] = []
        for entry in raw_detections:
            if not isinstance(entry, (tuple, list)) or len(entry) < 2:
                continue
            raw_box, score = entry[0], entry[1]
            if (
                not isinstance(raw_box, (tuple, list))
                or len(raw_box) != 4
                or not isinstance(score, (int, float))
                or isinstance(score, bool)
            ):
                continue
            left = max(0, min(bound_w, int(raw_box[0])))
            top = max(0, min(bound_h, int(raw_box[1])))
            right = max(0, min(bound_w, int(raw_box[2])))
            bottom = max(0, min(bound_h, int(raw_box[3])))
            if score >= _ANCHOR_MIN_DET_SCORE and (right - left) >= 12 and (bottom - top) >= 10:
                filtered.append(((left, top, right, bottom), float(score)))

        if not filtered:
            return _LocateOutcome(size, (None,) * target_count, ("",) * target_count, False, True)

        indexed_filtered = [(box, str(det_idx)) for det_idx, (box, _) in enumerate(filtered)]
        joined_rows = _join_line_fragments_with_members(indexed_filtered)
        det_to_row: dict[int, int] = {}
        row_info: list[tuple[Box, tuple[Box, ...]]] = []
        for r_idx, (r_box, _r_text, r_members) in enumerate(joined_rows):
            r_member_boxes = tuple(m_box for m_box, _ in r_members)
            row_info.append((r_box, r_member_boxes))
            for _m_box, det_idx_str in r_members:
                det_to_row[int(det_idx_str)] = r_idx

        grouped = _group_dialogue_lines_with_members(indexed_filtered)
        allow_tiny = any(sum(ch.isalnum() for ch in t) <= 3 for t in target_texts)
        candidates: list[_CandidateBlock] = []
        for merged_box, _placeholder, raw_members in grouped:
            bw = merged_box[2] - merged_box[0]
            bh = merged_box[3] - merged_box[1]
            if not allow_tiny and bw < width * 0.055 and bh < height * 0.055:
                continue
            seen_row_ids: list[int] = []
            for _m_box, det_idx_str in raw_members:
                r_idx = det_to_row[int(det_idx_str)]
                if r_idx not in seen_row_ids:
                    seen_row_ids.append(r_idx)
            cand_rows = tuple(row_info[r_idx] for r_idx in seen_row_ids)
            member_boxes = tuple(m_box for _r_box, r_members in cand_rows for m_box in r_members)
            candidates.append(_CandidateBlock(merged_box, member_boxes, cand_rows))

        candidates.sort(
            key=lambda b: (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]),
            reverse=True,
        )
        candidates = candidates[:_MAX_ANCHOR_CANDIDATES]
        if not candidates:
            return _LocateOutcome(size, (None,) * target_count, ("",) * target_count, False, True)

        flat_boxes = [m_box for cand in candidates for m_box in cand.member_boxes]
        rec_lines = self._run_anchor_recognizer(frame, flat_boxes, revision)
        matched_boxes: list[Box | None] = [None] * target_count
        matched_ocrs: list[str] = [""] * target_count

        if rec_lines is not None:
            expanded_candidates: list[_CandidateBlock] = []
            block_texts: list[str] = []
            cursor = 0
            for cand in candidates:
                row_texts: list[str] = []
                for _r_box, r_members in cand.rows:
                    count = len(r_members)
                    slice_lines = rec_lines[cursor:cursor + count]
                    cursor += count
                    row_texts.append(" ".join(s.strip() for s in slice_lines if s and s.strip()))
                blk_text = " ".join(rt for rt in row_texts if rt)

                should_split = False
                if target_count >= 2 and len(cand.rows) >= 2:
                    qualifying_by_row: list[set[int]] = [set() for _ in row_texts]
                    for t_idx, src_text in enumerate(target_texts):
                        merged_sim = match_anchor(src_text, blk_text)
                        for r_idx, r_text in enumerate(row_texts):
                            row_sim = match_anchor(src_text, r_text)
                            if row_sim >= _ANCHOR_MIN_SIMILARITY and row_sim > merged_sim + 0.04:
                                qualifying_by_row[r_idx].add(t_idx)
                    non_empty_rows = [s for s in qualifying_by_row if s]
                    if len(non_empty_rows) >= 2 and len(set().union(*non_empty_rows)) >= 2:
                        should_split = True

                if should_split:
                    for (r_box, r_members), r_text in zip(cand.rows, row_texts):
                        expanded_candidates.append(
                            _CandidateBlock(r_box, r_members, ((r_box, r_members),))
                        )
                        block_texts.append(r_text)
                else:
                    expanded_candidates.append(cand)
                    block_texts.append(blk_text)

            scored_pairs: list[tuple[float, int, int]] = []
            for item_idx, src_text in enumerate(target_texts):
                for block_idx, blk_text in enumerate(block_texts):
                    sim = match_anchor(src_text, blk_text)
                    if sim >= _ANCHOR_MIN_SIMILARITY:
                        scored_pairs.append((sim, item_idx, block_idx))

            scored_pairs.sort(key=lambda entry: (entry[0], -entry[1], -entry[2]), reverse=True)
            used_items: set[int] = set()
            used_blocks: set[int] = set()
            for _sim, item_idx, block_idx in scored_pairs:
                if item_idx in used_items or block_idx in used_blocks:
                    continue
                used_items.add(item_idx)
                used_blocks.add(block_idx)
                matched_boxes[item_idx] = expanded_candidates[block_idx].box
                matched_ocrs[item_idx] = block_texts[block_idx]

            return _LocateOutcome(size, tuple(matched_boxes), tuple(matched_ocrs), True, True)

        # Geometry fallback when anchor recognizer is unavailable.
        geom_blocks = [
            cand for cand in candidates
            if (cand.box[2] - cand.box[0]) >= width * 0.075
            and not (cand.box[1] < height * 0.16 and (cand.box[2] - cand.box[0]) < width * 0.25)
        ]
        if target_count == 1:
            zone_blocks = [
                cand for cand in geom_blocks
                if 0.32 * height <= ((cand.box[1] + cand.box[3]) / 2.0) <= 0.96 * height
            ]
            best = max(
                zone_blocks,
                key=lambda c: (c.box[2] - c.box[0], (c.box[2] - c.box[0]) * (c.box[3] - c.box[1])),
                default=None,
            )
            if best is not None:
                matched_boxes[0] = best.box
        else:
            zone_blocks = [
                cand for cand in geom_blocks
                if 0.18 * height <= ((cand.box[1] + cand.box[3]) / 2.0) <= 0.96 * height
            ]
            top_n = sorted(
                zone_blocks,
                key=lambda c: (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]),
                reverse=True,
            )[:target_count]
            top_n.sort(key=lambda c: (c.box[1], c.box[0]))
            for idx, cand in enumerate(top_n):
                matched_boxes[idx] = cand.box

        return _LocateOutcome(size, tuple(matched_boxes), tuple(matched_ocrs), False, True)

    def _fail(self, error):
        with self._condition:
            if not self._closed:
                self._error = str(error)
        self.close()

    def poll(self):
        with self._condition:
            if self._error:
                raise RuntimeError(self._error)
            result, self._result = self._result, None
            return result

    def poll_hook_notice(self) -> tuple[str, str] | None:
        with self._condition:
            if not self._hook_notices:
                return None
            return self._hook_notices.popleft()

    def _append_hook_notice(self, status_code: str, message: str) -> None:
        with self._condition:
            if not self._closed:
                self._hook_notices.append((status_code, message))

    def discover_hooks_via_ocr(self) -> bool:
        with self._condition:
            if self._closed:
                return False
            if self._ocr_probe_factory is None:
                self._hook_notices.append((
                    "discover_missing_ocr",
                    "Cần cài thêm PP-OCRv6 Small Rec trong Quản lý mô hình để dùng Tự dò bằng OCR.",
                ))
                return False
            if self._discovering_ocr:
                return False
            self._discovering_ocr = True
        Thread(
            target=self._run_ocr_discovery,
            name="text-hook-ocr-discover",
            daemon=True,
        ).start()
        return True

    def _run_ocr_discovery(self) -> None:
        probe = None
        try:
            frame, _region = self._grab_dialogue_frame()
            if frame is None or self._stop.is_set() or getattr(frame, "size", 0) == 0:
                self._append_hook_notice(
                    "discover_empty",
                    "Không chụp được khung hình cửa sổ game để đọc OCR.",
                )
                return
            with self._condition:
                if self._closed or self._ocr_probe_factory is None:
                    return
                factory = self._ocr_probe_factory
            probe = factory()
            if probe is None or self._stop.is_set():
                return
            h = frame.shape[0]
            y0 = int(h * 0.50)
            y1 = min(h, int(h * 0.96))
            if y1 > y0:
                cropped = np.ascontiguousarray(frame[y0:y1, :])
                samples = _extract_ocr_discovery_samples(probe.ocr(cropped))
            else:
                samples = []
            if not samples and not self._stop.is_set():
                samples = _extract_ocr_discovery_samples(probe.ocr(frame))
            if self._stop.is_set():
                return
            if not samples:
                self._append_hook_notice(
                    "discover_empty",
                    "Không nhận diện được câu thoại nào trên màn hình — hãy mở hộp thoại rõ chữ rồi thử lại.",
                )
                return
            payload = json.dumps({"cmd": "discover", "samples": samples}, ensure_ascii=False) + "\n"
            with self._condition:
                helper = None if self._closed else self._helper
            if helper is None or getattr(helper, "stdin", None) is None:
                return
            with self._helper_stdin_lock:
                if self._stop.is_set():
                    return
                helper.stdin.write(payload)
                helper.stdin.flush()
        except (OSError, RuntimeError, ValueError, Win32Error) as error:
            if not self._stop.is_set():
                _LOG.warning("Text hook OCR auto-discovery failed: %s", error)
                self._append_hook_notice(
                    "discover_empty",
                    "Không thể chạy Tự dò bằng OCR lúc này — hãy thử lại khi hộp thoại đang mở.",
                )
        finally:
            if probe is not None:
                with suppress(Exception):
                    probe.close()
            with self._condition:
                self._discovering_ocr = False

    @property
    def source_revision(self):
        with self._condition:
            return self._revision + self._layout_revision

    def poll_snapshot(self):
        with self._condition:
            return self._revision + self._layout_revision, self.poll()

    def clear(self):
        inflight = (None, None)
        with self._condition:
            self._clear_subtitle()
            inflight = self._capture_inflight(self._inflight_models)
        self._invoke_cancel(*inflight)

    def _clear_subtitle(self):
        self._anchor_matcher = None
        self._last_detection = None
        self._anchor_batch = None
        self._widgets.reset()
        self._revision += 1
        if self._dialogue is not None:
            self._dialogue.clear()
        self._slots[0].clear()
        self._slots[1].clear()
        self._previous = None
        self._previous_speaker = ""
        self._pending_speaker = ""
        self._result = self._pending = None

    def _clear_slot0_and_context_locked(self):
        self._anchor_matcher = None
        self._last_detection = None
        self._anchor_batch = None
        self._revision += 1
        if self._dialogue is not None:
            self._dialogue.clear()
        self._slots[0].clear()
        self._previous = None
        self._previous_speaker = ""
        self._pending_speaker = ""
        self._pending = None
        if self._dual_streams and self._slots[1].active_items:
            self._result = _build_combined_subtitle(self._slots[1].active_items, is_partial=False)
        else:
            self._result = None
        self._cache.clear()
        self._history.clear()
        self._published_revision = None
        self.token_count = 0

    def clear_context(self):
        inflight = (None, None)
        with self._condition:
            self._clear_context()
            inflight = self._capture_inflight(self._inflight_models)
        self._invoke_cancel(*inflight)

    def _clear_context(self):
        self._clear_subtitle()
        self._cache.clear()
        self._history.clear()
        self._published_revision = None
        self.token_count = 0

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._anchor_matcher = None
            self._anchor_batch = None
            self._last_capture_frame = self._last_detection = None
            self._stop.set()
            inflight = self._capture_inflight(self._inflight_models)
            self._inflight_models = None
            helper, models, detector, anchor_rec = (
                self._helper,
                self._models,
                self._detector,
                self._anchor_rec,
            )
            self._models = self._detector = self._anchor_rec = None
            capture_stack, self._capture_stack = self._capture_stack, None
            self._capture = None
            executor, self._locate_executor = self._locate_executor, None
            if helper is not None:
                pid = self._target.pid
                detached = Event()
                with _SHUTDOWNS_LOCK:
                    _HELPER_SHUTDOWNS.setdefault(pid, set()).add(detached)
            self._condition.notify_all()
        self._invoke_cancel(*inflight)
        # Finish reaping children before Python exits. Setup can replace its runtime after that.
        if helper is not None:
            Thread(
                target=self._stop_helper,
                args=(pid, helper, detached, self._helper_stdin_lock),
                daemon=False,
            ).start()
        if models is not None:
            Thread(target=models.close, daemon=False).start()
        if detector is not None:
            Thread(target=detector.close, daemon=False).start()
        if anchor_rec is not None:
            Thread(target=anchor_rec.close, daemon=False).start()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        if capture_stack is not None:
            with suppress(Exception):
                capture_stack.close()

    def _wait_for_previous_helper(self):
        while not self._stop.is_set():
            with _SHUTDOWNS_LOCK:
                detached = next(iter(_HELPER_SHUTDOWNS.get(self._target.pid, ())), None)
            if detached is None:
                return True
            detached.wait(0.1)
        return False

    @staticmethod
    def _stop_helper(pid, helper, detached, stdin_lock=None):
        try:
            if stdin_lock is not None:
                with stdin_lock:
                    with suppress(OSError, ValueError):
                        helper.stdin.close()
            else:
                with suppress(OSError, ValueError):
                    helper.stdin.close()
            try:
                helper.wait(timeout=22)
            except subprocess.TimeoutExpired:
                helper.kill()
                helper.wait()
        finally:
            with _SHUTDOWNS_LOCK:
                shutdowns = _HELPER_SHUTDOWNS[pid]
                shutdowns.remove(detached)
                if not shutdowns:
                    del _HELPER_SHUTDOWNS[pid]
                detached.set()
