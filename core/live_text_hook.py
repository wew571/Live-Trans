"""Read and translate text streams from a selected Windows game."""

import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import OrderedDict, deque
from contextlib import closing, suppress
from ctypes import wintypes
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Condition, Event, Lock, Thread
from time import monotonic

from pywintypes import error as Win32Error

from core.live_text_processing import normalize_live_text, read_cached_translation, remember_translation
from core.live_translation import Box, _vision_text_regions
from core.ocr_settings import valid_history_turns
from core.window_capture import list_windows, open_window_capture


_ATRI_EXE = "atri-mydearmoments-.exe"
_JAPANESE = re.compile(r"[\u3041-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
_ATRI_LINE_BREAK = re.compile(r"[ \t]*(?:\\r\\n|\\n|\\?[\r\n]+)[ \t]*")
_ATRI_REPEATED_QUOTE = re.compile(r"(「[^「」]+」)(?:\1)+")
_ATRI_SENTENCE_BREAK = re.compile(r"(?<=[。！？])(?=[^」』])")
_KANA = re.compile(r"[\u3041-\u309f\u30a1-\u30fa]")
_SIMPLIFIED_CHINESE = re.compile(r"[这们说还无时复觉书语发见对岁进过边为从]")
_MAX_STREAMS = 128
_MAX_PREVIEW_LENGTH = 240
_SHUTDOWNS_LOCK = Lock()
_HELPER_SHUTDOWNS: dict[int, set[Event]] = {}


class HookError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def load_game_path(root: Path) -> Path | None:
    try:
        value = (root / "models/text-hook/game.txt").read_text(encoding="utf-8").strip()
        return Path(value) if value else None
    except (OSError, UnicodeError, ValueError):
        return None


def save_game_path(root: Path, path: Path) -> None:
    _write_setting(root / "models/text-hook/game.txt", str(path))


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
    return root / "models/text-hook/streams" / f"{key}.json"


def _load_stream_setting(path: Path) -> str | None:
    try:
        stream = json.loads(path.read_text(encoding="utf-8"))
        return stream if isinstance(stream, str) and stream else None
    except (OSError, ValueError):
        return None


def _window_executable(pid: int) -> Path | None:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.QueryFullProcessImageNameW.argtypes = (
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
    )
    kernel.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        path = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(path))
        return Path(path.value) if kernel.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size)) else None
    finally:
        kernel.CloseHandle(handle)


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


class LiveTextHookSession:
    """Translate hook text and optionally locate the original dialogue on screen."""

    def __init__(self, root, target, models_factory, *, detector_factory=None, detector_size="small",
                 game_path=None, contextual=False, history_turns=2, rules=""):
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
        self._history = deque(maxlen=history_turns)
        self._helper = None
        self._models = None
        self._detector = None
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
            with self._condition:
                if self._closed:
                    return
                self._stream_path = stream_path
                self._saved_stream = saved_stream
                if _is_atri(game):
                    self._dialogue = AtriDialogue(self._target.pid)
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
                    with self._condition:
                        if self._closed:
                            return
                        self._read_event(event)
            raise RuntimeError("Text Hook disconnected from the selected game.")
        except (OSError, RuntimeError, ValueError) as error:
            self._fail(error)

    def _read_event(self, event):
        raw = event.get("text")
        stream_id = event.get("stream", event.get("hook"))
        if (event.get("pid") != self._target.pid or not isinstance(stream_id, str) or not stream_id
                or not isinstance(raw, str)):
            return
        preview = normalize_live_text(raw, True, minimum_alnum=1)
        if not preview:
            return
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
                    self._queue_text(dialogue)
                return
        if self._selected_stream == stream_id:
            self._queue_event(event)

    def _queue_event(self, event):
        if self._dialogue is not None and event.get("hook") == "EmbedKrkrZ":
            text = self._dialogue.read(event)
        else:
            text = event["text"]
        if text:
            self._queue_text(text)

    def _queue_text(self, text):
        normalized = normalize_live_text(text, True, minimum_alnum=1)
        if not normalized or normalized == self._previous:
            return
        self._previous = normalized
        self._revision += 1
        self._pending = normalized
        self._result = None
        self._condition.notify_all()

    def streams(self) -> tuple[HookStream, ...]:
        with self._condition:
            return tuple(self._streams.values())

    @property
    def selected_stream(self) -> str | None:
        with self._condition:
            return self._selected_stream

    def select_stream(self, stream_id: str) -> None:
        with self._condition:
            if self._closed or stream_id not in self._streams:
                raise ValueError("The selected text stream is unavailable.")
            if stream_id != self._saved_stream:
                self._save_stream(stream_id)
            if stream_id != self._selected_stream:
                self._selected_stream = stream_id
                self._clear_context()
                self._queue_event(self._stream_events[stream_id])

    def _save_stream(self, stream_id):
        _write_setting(self._stream_path, json.dumps(stream_id))
        self._saved_stream = stream_id

    def configure_context(self, *, history_turns, rules):
        if not valid_history_turns(history_turns) or not isinstance(rules, str):
            raise ValueError("Invalid live translation context settings.")
        with self._condition:
            if self._closed or not self._contextual:
                return
            rules_changed = rules != self._rules
            if not rules_changed and history_turns == self._history.maxlen:
                return
            self._rules = rules
            if rules_changed:
                self._history.clear()
            elif self._history and self._published_revision == self._revision:
                # The line being retranslated must not appear in its own context.
                self._history.pop()
            latest = self._previous
            self._cache.clear()
            self._clear_subtitle()
            self._history = deque(self._history, maxlen=history_turns)
            if latest is not None:
                self._queue_text(latest)

    def _translate(self):
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closed or self._pending is not None)
                    if self._closed:
                        return
                    text, self._pending = self._pending, None
                    revision = self._revision
                    history = tuple(self._history)
                    rules = self._rules
                    cache_key = (text, history) if self._contextual else text
                    translated = read_cached_translation(self._cache, cache_key)
                    if translated is None and self._models is None:
                        self._models = self._models_factory()
                    models = self._models
                size, box = self._locate_dialogue()
                with self._condition:
                    if self._closed or revision != self._revision:
                        continue
                token_count = 0
                if translated is None:
                    if self._contextual:
                        translated = models.translate_contextual(
                            text, role="dialogue", rules=rules, speaker="", history=history,
                        )
                    else:
                        translated = models.translate([text])[0]
                    token_count = getattr(models, "last_token_count", 0)
                with self._condition:
                    if not self._closed and revision == self._revision:
                        remember_translation(self._cache, cache_key, translated)
                        if translated.strip():
                            self._result = HookSubtitle(text, translated, size, box)
                            if self._contextual:
                                self._history.append(("", text, translated))
                                self._published_revision = revision
                        self.token_count = token_count
        except (OSError, RuntimeError, ValueError) as error:
            self._fail(error)

    def _locate_dialogue(self):
        if self._dialogue is None or self._detector_factory is None:
            return None, None
        try:
            region = self._target.bounds()
            if region is None:
                return None, None
            frame = None
            with open_window_capture(self._target.hwnd) as capture:
                deadline = monotonic() + 0.28
                while monotonic() < deadline and not self._stop.wait(0.025):
                    current = capture.grab(region)
                    if current is not None:
                        frame = current
                        if monotonic() + 0.14 >= deadline:
                            break
            if frame is None or self._stop.is_set():
                return None, None
            with self._condition:
                if self._closed:
                    return None, None
                if self._detector is None:
                    self._detector = self._detector_factory()
                detector = self._detector
            boxes = detector.detect_text(frame, size=self._detector_size)
            size = region[2:]
            return size, dialogue_box(boxes, *size)
        except (OSError, RuntimeError, ValueError, Win32Error):
            if self._detector is not None:
                self._detector.close()
                self._detector_factory = None
            return None, None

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
        with self._condition:
            self._clear_subtitle()

    def _clear_subtitle(self):
        self._revision += 1
        if self._dialogue is not None:
            self._dialogue.clear()
        self._previous = None
        self._result = self._pending = None

    def clear_context(self):
        with self._condition:
            self._clear_context()

    def _clear_context(self):
        self._clear_subtitle()
        self._cache.clear()
        self._history.clear()

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            helper, models, detector = self._helper, self._models, self._detector
            if helper is not None:
                pid = self._target.pid
                detached = Event()
                with _SHUTDOWNS_LOCK:
                    _HELPER_SHUTDOWNS.setdefault(pid, set()).add(detached)
            self._condition.notify_all()
            # Finish reaping children before Python exits. Setup can replace its runtime after that.
            if helper is not None:
                Thread(target=self._stop_helper, args=(pid, helper, detached), daemon=False).start()
            if models is not None:
                Thread(target=models.close, daemon=False).start()
            if detector is not None:
                Thread(target=detector.close, daemon=False).start()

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
