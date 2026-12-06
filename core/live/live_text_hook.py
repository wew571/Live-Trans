"""Read and translate text streams from a selected Windows game."""

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from collections import OrderedDict, deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition, Event, Lock, Thread
from time import monotonic

import numpy as np
from pywintypes import error as Win32Error

from core.config import config_dir
from core.game.live_game_script import GameScript
from core.translation.live_models import (
    LiveRequestCancelled,
    RecoverableLiveModelError,
    cancel_inflight_request,
    capture_inflight_request,
)
from core.live.live_text_processing import normalize_live_text, read_cached_translation, remember_translation
from core.live.live_translation import Box, _supported_kwargs, _vision_text_regions
from core.settings.ocr_settings import normalize_qwen_temperature, valid_history_turns
from core.window_capture import list_windows, open_window_capture
from core.window_capture import window_executable as _window_executable


_ATRI_EXE = "atri-mydearmoments-.exe"
_JAPANESE = re.compile(r"[\u3041-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
_ATRI_LINE_BREAK = re.compile(r"[ \t]*(?:\\r\\n|\\n|\\?[\r\n]+)[ \t]*")
_ATRI_REPEATED_QUOTE = re.compile(r"(「[^「」]+」)(?:\1)+")
_ATRI_SENTENCE_BREAK = re.compile(r"(?<=[。！？])(?=[^」』])")
_KANA = re.compile(r"[\u3041-\u309f\u30a1-\u30fa]")
_SIMPLIFIED_CHINESE = re.compile(r"[这们说还无时复觉书语发见对岁进过边为从]")
_MAX_STREAMS = 128
_MAX_PREVIEW_LENGTH = 240
_CAPTURE_POLL_TIMEOUT_SECONDS = 0.08
_CAPTURE_POLL_STEP_SECONDS = 0.015
_MAX_CAPTURE_POLLS = 6
_DETECTOR_COOLDOWN_SECONDS = 2.0
_MAX_DETECTOR_ERRORS = 3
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
    canonical_path = os.path.normcase(str(game))
    key = hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()
    return config_dir(root) / "text-hook" / "streams" / f"{key}.json"


def _legacy_stream_setting(root: Path, game: Path) -> Path:
    canonical_path = os.path.normcase(str(game))
    key = hashlib.sha256(canonical_path.encode("utf-8")).hexdigest()
    return root / "models/text-hook/streams" / f"{key}.json"


def _load_stream_setting(path: Path) -> str | None:
    try:
        stream = json.loads(path.read_text(encoding="utf-8"))
        return stream if isinstance(stream, str) and stream else None
    except (OSError, ValueError):
        return None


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

    def read(self, event):
        if event.get("pid") != self._pid or event.get("hook") != "EmbedKrkrZ":
            return None
        raw = event.get("text")
        if not isinstance(raw, str):
            return None
        original = raw.strip()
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
            if 0 < repeat < len(text):
                text = text[:repeat]
        text = _ATRI_REPEATED_QUOTE.sub(r"\1", text)
        text = _clean_unquoted_sentences(text)
        if not _JAPANESE.search(text) or text == self._previous:
            return None
        self._previous = text
        return original if text == flattened else text

    def clear(self):
        self._previous = None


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


class LiveTextHookSession:
    """Translate hook text and optionally locate the original dialogue on screen."""

    def __init__(self, root, target, models_factory, *, detector_factory=None, detector_size="small",
                 game_path=None, contextual=False, history_turns=2, rules="",
                 game_script: GameScript | None = None):
        if not valid_history_turns(history_turns):
            raise ValueError("Invalid live translation history length.")
        self._root = root
        self._target = target
        self._game_path = Path(game_path).resolve() if game_path is not None else None
        self._models_factory = models_factory
        self._detector_factory = detector_factory
        self._detector_size = detector_size
        self._condition = Condition()
        self._dialogue = None
        self._stream_path = None
        self._saved_stream = None
        self._selected_stream = None
        self._stream_events = OrderedDict()
        self._streams = {}
        self._previous = None
        self._cache = OrderedDict()
        self._contextual = contextual
        self._rules = rules
        self._game_script = game_script
        self._qwen_temperature: float | None = None
        self._history = deque(maxlen=history_turns)
        self._helper = None
        self._models = None
        self._inflight_models = None
        self._detector = None
        self._detector_errors = 0
        self._detector_retry_at = 0.0
        self._capture_stack = None
        self._capture = None
        self._last_capture_frame = None
        self._last_box = None
        self._locate_executor = None
        self._preload_models = False
        self._pending = self._result = self._error = None
        self._closed = False
        self._stop = Event()
        self._revision = 0
        self._published_revision = None
        self.token_count = 0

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
            saved_stream = _load_stream_setting(stream_path)
            if saved_stream is None and not stream_path.is_file():
                saved_stream = _load_stream_setting(_legacy_stream_setting(self._root, game))
            with self._condition:
                if self._closed:
                    return
                self._stream_path = stream_path
                self._saved_stream = saved_stream
                if _is_atri(game):
                    self._dialogue = AtriDialogue(self._target.pid)
                if (self._saved_stream is not None or self._dialogue is not None) and not self._has_script_entries():
                    self._preload_models = True
                    self._condition.notify_all()
                worker = self._root / "third_party/lunahook/worker.py"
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

    def _read_event(self, event):
        raw = event.get("text")
        stream_id = event.get("stream", event.get("hook"))
        if (event.get("pid") != self._target.pid or not isinstance(stream_id, str) or not stream_id
                or not isinstance(raw, str)):
            return False
        preview = normalize_live_text(raw, True, minimum_alnum=1)
        if not preview:
            return False
        if stream_id not in self._streams and len(self._streams) >= _MAX_STREAMS:
            oldest = next(key for key in self._stream_events if key != self._selected_stream)
            self._streams.pop(oldest)
            self._stream_events.pop(oldest)
        label = event.get("label") or event.get("hook")
        self._streams[stream_id] = HookStream(
            stream_id, label if isinstance(label, str) else stream_id, preview[:_MAX_PREVIEW_LENGTH],
        )
        self._stream_events[stream_id] = event
        self._stream_events.move_to_end(stream_id)
        if self._selected_stream is None:
            if stream_id == self._saved_stream:
                self._selected_stream = stream_id
            elif self._saved_stream is None and self._dialogue is not None:
                dialogue = self._dialogue.read(event)
                if dialogue:
                    self._selected_stream = stream_id
                    # A read-only configuration must not stop the default ATRI stream.
                    with suppress(OSError):
                        self._save_stream(stream_id)
                    return self._queue_text(dialogue)
                return False
        if self._selected_stream == stream_id:
            return self._queue_event(event)
        return False

    def _queue_event(self, event):
        if self._dialogue is not None and event.get("hook") == "EmbedKrkrZ":
            text = self._dialogue.read(event)
        else:
            text = event["text"]
        if text:
            return self._queue_text(text)
        return False

    def _queue_text(self, text):
        normalized = normalize_live_text(text, True, minimum_alnum=1)
        if not normalized or normalized == self._previous:
            return False
        self._previous = normalized
        self._revision += 1
        self._pending = normalized
        self._result = None
        self._condition.notify_all()
        return True

    def streams(self) -> tuple[HookStream, ...]:
        with self._condition:
            return tuple(self._streams.values())

    @property
    def selected_stream(self) -> str | None:
        with self._condition:
            return self._selected_stream

    def select_stream(self, stream_id: str) -> None:
        inflight = (None, None)
        with self._condition:
            if self._closed or stream_id not in self._streams:
                raise ValueError("The selected text stream is unavailable.")
            if stream_id != self._saved_stream:
                self._save_stream(stream_id)
            if stream_id != self._selected_stream:
                self._selected_stream = stream_id
                self._clear_context()
                self._queue_event(self._stream_events[stream_id])
                inflight = self._capture_inflight(self._inflight_models)
        self._invoke_cancel(*inflight)

    def _save_stream(self, stream_id):
        _write_setting(self._stream_path, json.dumps(stream_id))
        self._saved_stream = stream_id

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
            latest = self._previous
            self._cache.clear()
            self._clear_subtitle()
            self._history = deque(self._history, maxlen=history_turns)
            if latest is not None:
                self._queue_text(latest)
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
                latest = self._previous
                self._clear_subtitle()
                if latest is not None:
                    self._queue_text(latest)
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
    def _track_inflight(self, models, revision: int):
        with self._condition:
            if self._closed or revision != self._revision:
                raise LiveRequestCancelled("Stale text hook translation request cancelled")
            self._inflight_models = models
        try:
            yield
        finally:
            with self._condition:
                if self._inflight_models is models:
                    self._inflight_models = None

    def _requeue_for_script_change_locked(self):
        if self._contextual and self._history and self._published_revision == self._revision:
            # Avoid duplicating the current line when re-evaluating with a different script state.
            self._history.pop()
            self._published_revision = None
        latest = self._previous
        self._cache.clear()
        self._clear_subtitle()
        if latest is not None:
            self._queue_text(latest)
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
        return self._dialogue is not None and self._detector_factory is not None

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

    def _submit_locate(self):
        if self._closed or not self._should_locate():
            return None
        if self._locate_executor is None:
            self._locate_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="text-hook-locate",
            )
        return self._locate_executor.submit(self._locate_dialogue)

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
        except (OSError, RuntimeError, ValueError, Win32Error):
            return None, None
        if region is not None and region[2:] == last_size:
            return last_size, last_box
        return None, None

    def _abort_inflight_turn(self, revision: int, locate_future) -> None:
        if locate_future is not None:
            locate_future.cancel()
        with self._condition:
            if (
                not self._closed
                and revision == self._revision
                and self._result is not None
                and self._result.is_partial
            ):
                self._result = None

    def _translate(self):
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._closed or self._pending is not None or (
                            self._preload_models and self._models is None and not self._has_script_entries()
                        )
                    )
                    if self._closed:
                        return
                    if (
                        self._pending is None
                        and self._preload_models
                        and self._models is None
                        and not self._has_script_entries()
                    ):
                        self._preload_models = False
                        preload = True
                    else:
                        preload = False
                        text, self._pending = self._pending, None
                        revision = self._revision
                        history = tuple(self._history)
                        rules = self._rules
                        script_hit = (
                            self._game_script.lookup(text)
                            if self._has_script_entries()
                            else None
                        )
                        cache_key = (text, history) if self._contextual else text
                        translated = (
                            script_hit
                            if script_hit is not None
                            else read_cached_translation(self._cache, cache_key)
                        )
                        models = self._models
                        locate_future = (
                            self._submit_locate()
                            if (script_hit is not None or translated is None)
                            else None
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

                size, box = None, None
                token_count = 0
                from_script = script_hit is not None
                cache_hit = not from_script and translated is not None
                if not from_script and not cache_hit:
                    if models is None:
                        models = self._ensure_models()
                        if models is None:
                            if locate_future is not None:
                                locate_future.cancel()
                            return

                    def emit_partial(partial_text: str) -> None:
                        if not isinstance(partial_text, str) or not partial_text.strip():
                            return
                        partial_size, partial_box = None, None
                        if locate_future is not None and locate_future.done():
                            try:
                                partial_size, partial_box = locate_future.result()
                            except (CancelledError, OSError, RuntimeError, ValueError, Win32Error):
                                partial_size, partial_box = None, None
                        if partial_size is None:
                            partial_size, partial_box = self._cached_dialogue_box()
                        with self._condition:
                            if self._closed or revision != self._revision:
                                return
                            if partial_size is not None and partial_box is not None:
                                self._last_box = (partial_size, partial_box)
                            self._result = HookSubtitle(
                                text, partial_text, partial_size, partial_box, is_partial=True,
                            )

                    try:
                        with self._track_inflight(models, revision):
                            if self._contextual:
                                call_kwargs = {}
                                if getattr(models, "supports_streaming", False) is True:
                                    call_kwargs = _supported_kwargs(
                                        models.translate_contextual, on_partial=emit_partial,
                                    )
                                translated = models.translate_contextual(
                                    text, role="dialogue", rules=rules, speaker="", history=history,
                                    **call_kwargs,
                                )
                            else:
                                translated = models.translate([text])[0]
                    except LiveRequestCancelled:
                        self._abort_inflight_turn(revision, locate_future)
                        continue
                    except RecoverableLiveModelError as error:
                        _LOG.warning("Skipping text hook line after recoverable translation error: %s", error)
                        self._abort_inflight_turn(revision, locate_future)
                        continue
                    token_count = getattr(models, "last_token_count", 0)
                elif cache_hit:
                    size, box = self._cached_dialogue_box()

                with self._condition:
                    if self._closed:
                        if locate_future is not None:
                            locate_future.cancel()
                        return
                    if revision != self._revision:
                        if locate_future is not None:
                            locate_future.cancel()
                        continue
                    if cache_hit and size is None:
                        locate_future = self._submit_locate()

                if locate_future is not None:
                    try:
                        size, box = locate_future.result()
                    except CancelledError:
                        size, box = None, None

                with self._condition:
                    if not self._closed and revision == self._revision:
                        if size is not None and box is not None:
                            self._last_box = (size, box)
                        if not from_script:
                            remember_translation(self._cache, cache_key, translated)
                        if translated.strip():
                            self._result = HookSubtitle(text, translated, size, box, is_partial=False)
                            if self._contextual:
                                self._history.append(("", text, translated))
                                self._published_revision = revision
                        elif self._result is not None and self._result.is_partial:
                            self._result = None
                        self.token_count = token_count
        except (OSError, RuntimeError, ValueError) as error:
            self._fail(error)

    def _reset_capture(self):
        with self._condition:
            capture_stack, self._capture_stack = self._capture_stack, None
            self._capture = None
            self._last_capture_frame = None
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
                if region is None or self._stop.is_set():
                    return None, None
                capture, was_existing = self._ensure_capture()
                if capture is None or self._stop.is_set():
                    return None, None
                with self._condition:
                    previous_frame = self._last_capture_frame
                current = capture.grab(region)
                frame = current
                deadline = monotonic() + _CAPTURE_POLL_TIMEOUT_SECONDS
                polls = 0
                while not self._stop.is_set() and polls < _MAX_CAPTURE_POLLS and (
                    frame is None or (previous_frame is not None and np.array_equal(frame, previous_frame))
                ):
                    remaining = deadline - monotonic()
                    if remaining <= 0 or self._stop.wait(min(_CAPTURE_POLL_STEP_SECONDS, remaining)):
                        break
                    polls += 1
                    current = capture.grab(region)
                    if current is not None:
                        frame = current
                        if previous_frame is None or not np.array_equal(frame, previous_frame):
                            break
                if (frame is None and not self._stop.is_set() and previous_frame is not None
                        and getattr(previous_frame, "shape", None) is not None
                        and previous_frame.shape[:2] == (region[3], region[2])):
                    return previous_frame, region
                if frame is None or self._stop.is_set():
                    return None, None
                with self._condition:
                    self._last_capture_frame = frame.copy() if hasattr(frame, "copy") else frame
                return frame, region
            except (OSError, RuntimeError, ValueError, Win32Error) as error:
                if not self._stop.is_set():
                    _LOG.warning("Text hook window capture failed: %s", error)
                self._reset_capture()
                if not was_existing or self._stop.is_set() or attempt > 0:
                    return None, None
        return None, None

    def _locate_dialogue(self):
        with self._condition:
            if (self._closed or not self._should_locate()
                    or monotonic() < self._detector_retry_at):
                return None, None
        frame, region = self._grab_dialogue_frame()
        if frame is None or region is None or self._stop.is_set() or frame.size == 0:
            return None, None
        h = frame.shape[0]
        y0 = int(h * 0.55)
        y1 = min(h, int(h * 0.95))
        if y1 > y0:
            cropped = np.ascontiguousarray(frame[y0:y1, :])
        else:
            y0 = 0
            cropped = frame
        try:
            detector = self._ensure_detector()
            if detector is None:
                return None, None
            boxes = detector.detect_text(cropped, size=self._detector_size)
            with self._condition:
                self._detector_errors = 0
                self._detector_retry_at = 0.0
        except (OSError, RuntimeError, ValueError, Win32Error) as error:
            with self._condition:
                if self._closed:
                    return None, None
                failed_detector, self._detector = self._detector, None
                self._detector_errors += 1
                if self._detector_errors >= _MAX_DETECTOR_ERRORS:
                    self._detector_factory = None
                else:
                    self._detector_retry_at = monotonic() + _DETECTOR_COOLDOWN_SECONDS
            _LOG.warning("Text hook dialogue detection failed: %s", error)
            if failed_detector is not None:
                Thread(target=failed_detector.close, daemon=False).start()
            return None, None
        restored = [
            ((left, top + y0, right, bottom + y0), score)
            for (left, top, right, bottom), score in boxes
        ]
        size = region[2:]
        return size, dialogue_box(restored, *size)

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

    @property
    def source_revision(self):
        with self._condition:
            return self._revision

    def clear(self):
        inflight = (None, None)
        with self._condition:
            self._clear_subtitle()
            inflight = self._capture_inflight(self._inflight_models)
        self._invoke_cancel(*inflight)

    def _clear_subtitle(self):
        self._revision += 1
        if self._dialogue is not None:
            self._dialogue.clear()
        self._previous = None
        self._result = self._pending = None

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

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            inflight = self._capture_inflight(self._inflight_models)
            self._inflight_models = None
            helper, models, detector = self._helper, self._models, self._detector
            self._models = self._detector = None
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
            Thread(target=self._stop_helper, args=(pid, helper, detached), daemon=False).start()
        if models is not None:
            Thread(target=models.close, daemon=False).start()
        if detector is not None:
            Thread(target=detector.close, daemon=False).start()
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
    def _stop_helper(pid, helper, detached):
        try:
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
