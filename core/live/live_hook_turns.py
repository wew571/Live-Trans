"""Source evidence for Text Hook. No model, cache or overlay state."""

from dataclasses import dataclass, field, replace
import re

from core.live.live_hook_widgets import WidgetVersion


_MAX_GROUPS = 16
_MAX_LINES = 32
_CJK_LINE_WRAP = re.compile(r"(?<=[\u3040-\u30ff\u3400-\u9fff])[^\S\n]*\n[^\S\n]*(?=[\u3040-\u30ff\u3400-\u9fff])")


@dataclass(frozen=True)
class HookTurn:
    text: str
    speaker: str = ""
    role: str = "unknown"
    turn_id: str = ""
    sources: tuple[WidgetVersion, ...] = ()
    growing: bool = field(default=False, compare=False)
    completeness: str = "legacy"
    speaker_evidence: str = ""

    @property
    def accepts_speaker(self):
        return self.role in ("unknown", "dialogue")


@dataclass
class _Parts:
    started: float
    count: int
    role: str
    speaker: str
    lines: list[str] = field(default_factory=list)
    sources: tuple[WidgetVersion, ...] = ()


class HookTurnAssembler:
    """Bounded state per slot. Only explicit ordered line metadata authorizes joining."""

    def __init__(self):
        self.clear()

    def clear(self):
        self._parts = {}
        self._names = {}

    def discard_stale(self, current):
        self._parts = {k: p for k, p in self._parts.items() if current(p.sources)}
        self._names = {k: v for k, v in self._names.items() if current(v[2])}

    def live_sources(self):
        for part in self._parts.values():
            yield from part.sources
        for _started, _name, sources in self._names.values():
            yield from sources

    def discard(self, key):
        if isinstance(key, str):
            self._parts.pop(key, None)

    def feed(self, event, now, window, speaker_window):
        meta = event["turn"]
        sources = event.get("_sources", ())
        role = meta.get("role")
        if role not in ("speaker", "dialogue", "choice", "narration"):
            role = "unknown"
        key = meta.get("id")
        if not isinstance(key, str) or not key.strip() or len(key) > 128:
            key = ""
        if role == "speaker":
            if key:
                if len(self._names) >= _MAX_GROUPS:
                    self._names.pop(next(iter(self._names)))
                self._names[key] = (now, event["text"], sources)
            return None
        text = event["text"]
        speaker = event.get("speaker") if isinstance(event.get("speaker"), str) else ""
        completeness = meta.get("completeness", "legacy")
        if "index" in meta or "count" in meta:
            index, count = meta.get("index"), meta.get("count")
            if (not key or role == "choice" or type(count) is not int or type(index) is not int
                    or not 0 <= index < count <= _MAX_LINES):
                self._parts.pop(key, None)
                return None
            if index == 0:
                if len(self._parts) >= _MAX_GROUPS:
                    self._parts.pop(next(iter(self._parts)))
                self._parts[key] = _Parts(now, count, role, speaker)
            parts = self._parts.get(key)
            if parts is None:
                return None
            if (now - parts.started > window or parts.role != role or parts.count != count
                    or index != len(parts.lines) or (speaker and parts.speaker and speaker != parts.speaker)):
                del self._parts[key]
                return None
            parts.speaker = parts.speaker or speaker
            parts.sources += sources
            parts.lines.append(text)
            if len(parts.lines) < count:
                return None
            del self._parts[key]
            text, speaker = "\n".join(parts.lines), parts.speaker
            sources = parts.sources
            completeness = "full"
        elif key:
            self._parts.pop(key, None)
        name = self._names.pop(key, None)
        if name and now - name[0] <= speaker_window and not speaker and role == "dialogue":
            speaker = name[1]
            sources += name[2]
        return dict(event, text=text, speaker=speaker, _sources=sources, turn={"role": role, "id": key, "completeness": completeness})


def _wrap_equivalent(a, b):
    # Keep punctuation, numbers, case and English word boundaries intact.
    return ("\n" in a or "\n" in b) and " ".join(a.split()) == " ".join(b.split())


def is_widget_redraw(prior, new, *, same_burst=False):
    """Require the same turn ID, or a wrap-only redraw within one bounded burst."""
    if not new.turn_id and (not same_burst or ("\n" not in prior.text and "\n" not in new.text)):
        return False
    if not prior.sources or not new.sources or prior.role not in ("unknown", "dialogue", "narration"):
        return False
    old, current = prior.sources[0], new.sources[0]
    if old.stream != current.stream or old.object_id == current.object_id:
        return False
    if (prior.role, prior.speaker, prior.speaker_evidence, prior.completeness, prior.turn_id) != (
        new.role, new.speaker, new.speaker_evidence, new.completeness, new.turn_id,
    ):
        return False
    wrapped = prior.text != new.text and (
        _wrap_equivalent(prior.text, new.text)
        or _CJK_LINE_WRAP.sub("", prior.text) == _CJK_LINE_WRAP.sub("", new.text)
    )
    if new.turn_id:
        return prior.text == new.text or wrapped
    return same_burst and wrapped


def _progressive_chain(a, b, c):
    # Two complete options can share a prefix, even inside a word (行く / 行くな).
    # Require three growing snapshots. A repeated hover is not progress.
    if a.sources or b.sources or c.sources:
        return False
    if a.role != "unknown" or a.turn_id or a.speaker != b.speaker or a.speaker != c.speaker:
        return False
    if b.role != a.role or c.role != a.role or b.turn_id or c.turn_id:
        return False
    if not b.text.startswith(a.text) or len(b.text) <= len(a.text):
        return False
    if not (a.text[-1].isalpha() and b.text[len(a.text)].isalpha()):
        return False
    return (
        c.text.startswith(b.text) and len(c.text) > len(b.text)
        and not b.text[-1].isdigit()
    )


def add_to_burst(items: list[HookTurn], new: HookTurn, limit: int) -> bool:
    """Return whether new source content arrived. Timing alone never joins lines."""
    if len(items) >= 2 and _progressive_chain(items[-2], items[-1], new):
        longest = max(items[-1], new, key=lambda item: len(item.text))
        items[-2:] = [replace(longest, growing=True)]
        return True
    for i, prior in enumerate(items):
        if prior.sources != new.sources:
            continue
        if (prior.role, prior.turn_id, prior.speaker) != (new.role, new.turn_id, new.speaker):
            continue
        if prior.text == new.text or (new.role != "choice" and _wrap_equivalent(prior.text, new.text)):
            return False
        if prior.growing and i == len(items) - 1:
            if new.text.startswith(prior.text):
                items[i] = replace(new, growing=True)
                return True
            if prior.text.startswith(new.text):
                return False
    if len(items) >= limit:
        return False
    items.append(new)
    return True
