"""Bounded, session-local diagnostics. Never store payloads or game identifiers."""

from collections import Counter, deque
from hashlib import blake2s
from secrets import token_bytes
from threading import Lock
from time import monotonic


class HookTrace:
    def __init__(self, limit=256):
        self._lock = Lock()
        self._key = token_bytes(16)
        self._session = token_bytes(8).hex()
        self._start = monotonic()
        self._events = deque(maxlen=limit)
        self._counts = Counter()
        self._sequence = 0

    def record(self, reason, stream=""):
        # Only internal reason constants are allowed. Stream names can contain text.
        alias = blake2s(stream.encode("utf8", "replace"), key=self._key, digest_size=8).hexdigest() if stream else ""
        with self._lock:
            self._sequence += 1
            self._counts[reason] += 1
            self._events.append((self._sequence, round((monotonic() - self._start) * 1000), alias, reason))

    def snapshot(self):
        with self._lock:
            return dict(session=self._session, counts=dict(self._counts), events=tuple(self._events))
