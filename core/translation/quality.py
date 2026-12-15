"""Pure quality policies shared by live sources and translation engines."""

from dataclasses import dataclass
import re
from unicodedata import category, normalize


_SURROGATES = re.compile(r"[\ud800-\udfff]")
_REASONING = re.compile(r"</?think\s*>|^\s*Thinking Process\s*:", re.IGNORECASE)
_REPETITION = re.compile(r"(.{2,80}?)\1{7,}", re.DOTALL)
_NUMBERS = re.compile(r"[+\-\u2212]?\d+(?:[.,/]\d+)*")


class TranslationOutputError(RuntimeError):
    """Recoverable model output failure, not a broken runtime or worker."""


@dataclass(frozen=True)
class OutputAssessment:
    status: str
    issues: tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.status != "invalid"


def normalize_source(text: str, preserve_line_breaks: bool = True) -> str:
    text = normalize("NFC", _SURROGATES.sub("", text))
    if preserve_line_breaks:
        return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
    return " ".join(text.split())


def cache_text_key(source: str) -> str:
    """Ignore visual punctuation jitter, but preserve lexical and numeric distinctions."""
    text = normalize("NFKC", _SURROGATES.sub("", source)).casefold()
    out = []
    for i, ch in enumerate(text):
        before = text[i - 1] if i else ""
        after = text[i + 1] if i + 1 < len(text) else ""
        if category(ch)[0] in ("L", "N") or ch in "?!()":
            out.append(ch)
        elif ch in ("'", "\u2019") and before.isalpha() and after.isalpha():
            out.append("'")
        elif ch in ("+", "-", "\u2212") and after.isdigit():
            out.append("-" if ch == "\u2212" else ch)
        elif ch in (".", "/", "\u2044", ",") and before.isdigit() and after.isdigit():
            out.append("/" if ch == "\u2044" else ch)
        elif ch in "+-./" and before.isascii() and before.isalnum() and after.isascii() and after.isalnum():
            out.append(ch)
        elif ch in (",", ";", ":") and before.isascii() and before.isalpha():
            out.append(ch)
        elif ch.isspace():
            # English word boundaries carry meaning; Japanese line wrapping does not.
            left = next((c for c in reversed(out) if c != " "), "")
            right = text[i:].lstrip()[:1]
            if left.isascii() and left.isalnum() and right.isascii() and right.isalnum():
                if not out or out[-1] != " ":
                    out.append(" ")
    return "".join(out)


def contextual_cache_key(role, speaker, rules, source, glossary, history):
    source_key = cache_text_key(source)
    turns = tuple(history)
    if turns and turns[-1][0] == speaker and cache_text_key(turns[-1][1]) == source_key:
        turns = turns[:-1]
    context = tuple((name, cache_text_key(text), normalize_source(out)) for name, text, out in turns)
    return role, speaker, rules, source_key, tuple(glossary), context


def assess_translation(source, translation, *, complete=True, glossary=()) -> OutputAssessment:
    if not complete:
        return OutputAssessment("invalid", ("truncated",))
    if not isinstance(translation, str) or not translation.strip():
        return OutputAssessment("invalid", ("empty",))
    if _REASONING.search(translation):
        return OutputAssessment("invalid", ("reasoning",))
    if _SURROGATES.search(translation):
        return OutputAssessment("invalid", ("invalid_unicode",))
    repeated = _REPETITION.search(translation)
    if repeated and any(ch.isalnum() for ch in repeated.group(1)) and len(translation) > 60:
        # A genuinely repeated source is not evidence of a generation loop.
        if not isinstance(source, str) or not _REPETITION.search(source):
            return OutputAssessment("invalid", ("repetition",))
    issues = []
    if isinstance(source, str) and _NUMBERS.findall(source) != _NUMBERS.findall(translation):
        issues.append("numbers")
    if any(term in (source or "") and value not in translation for term, value in glossary):
        issues.append("glossary")
    return OutputAssessment("suspicious" if issues else "valid", tuple(issues))
