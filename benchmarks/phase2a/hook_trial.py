"""P6 trials. Run in a standalone process, never in the live application."""
from contextlib import contextmanager, ExitStack
from functools import lru_cache, wraps
from types import SimpleNamespace
from unittest.mock import patch

from common import OUT
from core.live import live_text_hook as h
from core.hook import text_cleaner as cleaner


def bounded(fn):
    cached = lru_cache(maxsize=128)(fn)

    @wraps(fn)
    def wrapper(text, *args, **kwargs):
        if not isinstance(text, str) or len(text) > 512:
            return fn(text, *args, **kwargs)
        return cached(text, *args, **kwargs)
    return wrapper


def session(models=None, dual=False, contextual=False):
    obj = h.LiveTextHookSession(OUT, SimpleNamespace(pid=7), lambda: models,
                                contextual=contextual, dual_streams=dual, history_turns=0)
    obj._selected_stream = "story"
    obj._selected_secondary_stream = "menu" if dual else None
    return obj


def event(key, seq, text, stream="story", **extra):
    return dict(pid=7, stream=stream, text=text, hook="Generic", label=stream.title(),
                source=dict(object_id=key, generation=1, seq=seq, op="update" if text else "clear"), **extra)


def submit(obj, events):
    for ev in events:
        cancel = (None, None)
        with obj._condition:
            if obj._read_event(ev):
                cancel = obj._capture_inflight(obj._inflight_models)
        obj._invoke_cancel(*cancel)


@contextmanager
def trial(enabled=True):
    if not enabled:
        yield
        return
    with ExitStack() as stack:
        for mod, name in [(cleaner, "strip_engine_tags"), (cleaner, "deduplicate_repeated_text"),
                          (h, "normalize_live_text")]:
            stack.enter_context(patch.object(mod, name, bounded(getattr(mod, name))))
        original = h.is_widget_redraw

        def redraw(old, new, *, same_burst=False):
            # Without an explicit ID, only line-wrap differences can qualify.
            if not new.turn_id and "\n" not in old.text and "\n" not in new.text:
                return False
            return original(old, new, same_burst=same_burst)

        stack.enter_context(patch.object(h, "is_widget_redraw", redraw))
        score = h._anchor_text_similarity
        normalize = bounded(h._normalize_anchor_text)
        stack.enter_context(patch.object(h, "_normalize_anchor_text", normalize))

        def match(a, b):
            if a == b:
                return float(bool(normalize(a)))
            return score(a, b)

        # Scores only, never OCR images, model output or conversation history.
        stack.enter_context(patch.object(h, "_anchor_text_similarity", lru_cache(maxsize=256)(match)))
        yield
