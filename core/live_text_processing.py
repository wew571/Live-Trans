"""Text cleanup and translation caching shared by live OCR and Text Hook."""

from unicodedata import normalize


_CACHE_SIZE = 1024


def normalize_live_text(source, preserve_line_breaks, *, minimum_alnum=2):
    normalized = normalize("NFC", source)
    if preserve_line_breaks:
        text = "\n".join(" ".join(line.split()) for line in normalized.splitlines() if line.strip())
    else:
        text = " ".join(normalized.split())
    return text if any(character.isalpha() for character in text) and sum(
        character.isalnum() for character in text
    ) >= minimum_alnum else ""


def read_cached_translation(cache, key):
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def remember_translation(cache, key, translation):
    cache[key] = translation
    if len(cache) > _CACHE_SIZE:
        cache.popitem(last=False)
