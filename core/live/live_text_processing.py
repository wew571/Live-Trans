"""Text cleanup and translation caching shared by live OCR and Text Hook."""

from difflib import SequenceMatcher
import re
from unicodedata import category, normalize


_CACHE_SIZE = 1024
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def strip_lone_surrogates(text: str) -> str:
    return _LONE_SURROGATE_RE.sub("", text)


_strip_lone_surrogates = strip_lone_surrogates


def normalize_live_text(source, preserve_line_breaks, *, minimum_alnum=2):
    normalized = normalize("NFC", strip_lone_surrogates(source))
    if preserve_line_breaks:
        text = "\n".join(" ".join(line.split()) for line in normalized.splitlines() if line.strip())
    else:
        text = " ".join(normalized.split())
    return text if any(character.isalpha() for character in text) and sum(
        character.isalnum() for character in text
    ) >= minimum_alnum else ""


def canonical_live_key(source: str) -> str:
    normalized = normalize("NFKC", strip_lone_surrogates(source)).casefold()
    n = len(normalized)
    out = []
    for i, ch in enumerate(normalized):
        if category(ch)[0] in ("L", "N") or ch in ("?", "!"):
            out.append(ch)
        elif ch in ("+", "-", "\u2212") and i + 1 < n and category(normalized[i + 1])[0] == "N":
            out.append("-" if ch == "\u2212" else ch)
        elif (
            ch in (".", "/", "\u2044")
            and i > 0
            and i + 1 < n
            and category(normalized[i - 1])[0] == "N"
            and category(normalized[i + 1])[0] == "N"
        ):
            out.append("/" if ch == "\u2044" else ch)
    return "".join(out)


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
    return SequenceMatcher(None, previous_key, candidate_key).ratio() >= min_similarity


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
