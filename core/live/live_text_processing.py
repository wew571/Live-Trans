"""Text cleanup and translation caching shared by live OCR and Text Hook."""

from difflib import SequenceMatcher
import re
from unicodedata import category, normalize

from core.translation.quality import cache_text_key, normalize_source


_CACHE_SIZE = 1024
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def strip_lone_surrogates(text: str) -> str:
    return _LONE_SURROGATE_RE.sub("", text)


_strip_lone_surrogates = strip_lone_surrogates


def normalize_live_text(source, preserve_line_breaks, *, minimum_alnum=2):
    text = normalize_source(source, preserve_line_breaks)
    return text if any(character.isalpha() for character in text) and sum(
        character.isalnum() for character in text
    ) >= minimum_alnum else ""


def canonical_live_key(source: str) -> str:
    return cache_text_key(source)


def is_ocr_noise_variant(
    previous_key: str,
    candidate_key: str,
    *,
    min_length: int = 12,
    min_similarity: float = 0.92,
) -> bool:
    if len(previous_key) < min_length or len(candidate_key) < min_length:
        return False
    if previous_key == candidate_key:
        return True
    if candidate_key.startswith(previous_key) or previous_key.startswith(candidate_key):
        return False
    if ("?" in previous_key) != ("?" in candidate_key) or ("!" in previous_key) != ("!" in candidate_key):
        return False
    if [ch for ch in previous_key if category(ch)[0] == "N" or ch in ("+", "-", ".", "/")] != [
        ch for ch in candidate_key if category(ch)[0] == "N" or ch in ("+", "-", ".", "/")
    ]:
        return False
    max_len = max(len(previous_key), len(candidate_key))
    if abs(len(previous_key) - len(candidate_key)) / max_len > (1.0 - min_similarity):
        return False
    matcher = SequenceMatcher(None, previous_key, candidate_key)
    if matcher.ratio() < min_similarity:
        return False
    # Only same-base kana voicing jitter is supported without fresh visual evidence.
    # Generic edit distance also merges negations, names and English word changes.
    return all(
        tag == "equal" or (
            tag == "replace" and i2 - i1 == j2 - j1
            and all(
                "\u3040" <= a <= "\u30ff" and "\u3040" <= b <= "\u30ff"
                and normalize("NFD", a)[0] == normalize("NFD", b)[0]
                for a, b in zip(previous_key[i1:i2], candidate_key[j1:j2], strict=True)
            )
        )
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
    )


def read_cached_translation(cache, key):
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def remember_translation(cache, key, translation, *, max_size=_CACHE_SIZE):
    cache[key] = translation
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)
