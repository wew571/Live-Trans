"""Only loaded in the standalone benchmark processes."""
from collections import defaultdict
from dataclasses import replace
from math import ceil, floor
from types import SimpleNamespace

import numpy as np
try:
    import cv2
except (ImportError, OSError):
    cv2 = None


def baseline(frame):
    return np.ascontiguousarray(frame[:, :, :3])


def convert(frame, backend=cv2):
    if (backend is not None and frame.ndim == 3 and frame.shape[2] == 4
            and frame.dtype == np.uint8 and frame.size):
        try:
            return backend.cvtColor(frame, backend.COLOR_BGRA2BGR)
        except backend.error:
            pass
    return baseline(frame)


def quad(rect):
    # Stable order matters for axis-aligned rectangles and tied coordinates.
    a, b, c, d = sorted(cv2.boxPoints(rect), key=lambda p: p[0])
    if a[1] > b[1]:
        a, b = b, a
    if c[1] > d[1]:
        c, d = d, c
    return np.array((a, c, d, b), dtype=np.float32)


def confidence(scores, points):
    h, w = scores.shape
    x, y = points.T
    left, top = max(0, floor(min(x))), max(0, floor(min(y)))
    right, bottom = min(w - 1, ceil(max(x))), min(h - 1, ceil(max(y)))
    mask = np.zeros((bottom - top + 1, right - left + 1), dtype=np.uint8)
    cv2.fillConvexPoly(mask, (points - (left, top)).astype(np.int32), 1)
    return cv2.mean(scores[top:bottom + 1, left:right + 1], mask=mask)[0]


class Index:
    """One immutable dictionary snapshot, rebuilt after replace()."""
    def __init__(self, candidates):
        self.items = candidates
        self.postings = defaultdict(list)
        for i, (key, _, _) in enumerate(candidates):
            # One edit can touch at most one of three disjoint chunks.
            # Use the first two characters of each chunk (len(key) >= 6).
            for pos in (0, len(key) // 3, 2 * len(key) // 3):
                self.postings[key[pos:pos + 2]].append(i)

    def select(self, text):
        seen, chosen = set(), set()
        for pair in set(zip(text, text[1:])):
            for i in self.postings.get(''.join(pair), ()):
                if i in seen:
                    chosen.add(i)
                else:
                    seen.add(i)
        return tuple(self.items[i] for i in sorted(chosen))


class Indexed:
    def __init__(self, source):
        self.source = source
        self.snapshot = None
        self.indices = {}

    def dialogue(self, text, *, include_speaker_names=False):
        from core.game.live_game_dictionary import GameDictionary, normalize_name
        state = self.source._state
        if not state.entries or text.isascii():
            return self.source.dialogue(text, include_speaker_names=include_speaker_names)
        if state is not self.snapshot:
            self.snapshot = state
            self.indices.clear()
        field = "fuzzy_glossary" if include_speaker_names else "fuzzy_dialogue"
        candidates = getattr(state, field)
        def filtered():
            # dialogue() only iterates when exact matching leaves a CJK segment.
            if field not in self.indices:
                self.indices[field] = Index(candidates)
            yield from self.indices[field].select(normalize_name(text))

        if len(candidates) >= 32:
            state = replace(state, **{field: filtered()})
        # Reuse the original exact match, ambiguity pool, edit rules and ordering.
        return GameDictionary.dialogue(SimpleNamespace(_state=state), text,
                                       include_speaker_names=include_speaker_names)
