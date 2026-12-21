"""Session-local identity for optional Text Hook widget snapshots."""

from collections import OrderedDict
from dataclasses import dataclass
from itertools import count


@dataclass(frozen=True)
class WidgetVersion:
    stream: str
    object_id: str
    generation: int
    seq: int
    order: int


@dataclass
class _Entry:
    version: WidgetVersion
    last_seq: int
    event: dict | None


def widget_meta(event):
    """Only a validated identifier can authorize a targeted mutation."""
    meta = event.get("source")
    if not isinstance(meta, dict):
        return None
    key = meta.get("object_id")
    if (not isinstance(key, str) or not key.strip() or key in ("0", "0x0")
            or len(key) > 128 or meta.get("op") not in ("update", "clear")):
        return None
    if not all(type(n) is int and 0 < n < 2**53 for n in (meta.get("generation"), meta.get("seq"))):
        return None
    return meta


_MAX_ENTRIES = 4096


class HookWidgets:
    """One registry per helper connection. Keep clear tombstones to reject late redraws."""

    def __init__(self):
        self._entries = OrderedDict()
        self._order = count()

    def current(self, sources):
        for source in sources:
            entry = self._entries.get((source.stream, source.object_id))
            if entry is None or entry.event is None or entry.version != source:
                return False
        return True

    def accept(self, stream, event, meta, *, protected=(), preferred_streams=(), active_keys=None):
        key = stream, meta["object_id"]
        generation, seq = meta["generation"], meta["seq"]
        previous = self._entries.get(key)
        clear = meta["op"] == "clear"
        if previous:
            old = previous.version
            if generation < old.generation:
                return None
            if generation == old.generation:
                if seq <= previous.last_seq or previous.event is None:
                    return None
                previous.last_seq = seq
                if (
                    not clear
                    and (active_keys is None or key in active_keys)
                    and all(previous.event.get(k) == event.get(k) for k in ("text", "speaker", "turn"))
                ):
                    return None
        if clear and not previous:
            # Never create a selectable stream or evict a live object for an unknown clear.
            if len(self._entries) >= _MAX_ENTRIES:
                return None
        if not previous and len(self._entries) >= _MAX_ENTRIES:
            expired = next((k for k, v in self._entries.items() if v.event is None), None)
            if expired is None and preferred_streams:
                expired = next(
                    (k for k in self._entries if k[0] not in preferred_streams and k not in protected),
                    None,
                )
            if expired is None:
                expired = next((k for k in self._entries if k not in protected), None)
            if expired is None:
                return None
            del self._entries[expired]
        order = (previous.version.order if previous and generation == previous.version.generation
                 else next(self._order))
        version = WidgetVersion(stream, key[1], generation, seq, order)
        self._entries[key] = _Entry(version, seq, None if clear else event)
        self._entries.move_to_end(key)
        return version

    def forget_stream(self, stream):
        for key in [key for key in self._entries if key[0] == stream]:
            del self._entries[key]

    def reset_stream(self, stream):
        # Clear cached snapshots for one stream while keeping sequence watermarks
        # and clear tombstones intact, without affecting sibling streams.
        for key, entry in self._entries.items():
            if key[0] == stream and entry.event is not None:
                entry.event = {}

    def reset(self):
        # Keep sequence watermarks across context changes. A redraw with a newer
        # sequence may be accepted again without reviving an older request.
        for entry in self._entries.values():
            if entry.event is not None:
                entry.event = {}
