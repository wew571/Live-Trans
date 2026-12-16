"""Persistent user-confirmed names and dialogue terminology for each game."""

import hashlib
import json
import ntpath
import os
import re
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Iterable
from unicodedata import normalize

from core.config import APP_NAME


_GAME_ID = re.compile(r"[a-zA-Z0-9_-]{1,100}")
_DOS_DEVICE = re.compile(r"(?:CON|PRN|AUX|NUL|(?:COM|LPT)[0-9])", re.IGNORECASE)
_LATIN_WORD_CHARACTER = r"[a-z0-9_\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff]"
_SPEAKER_ROW = re.compile(r"((?:\\[\\=]|\\(?![\\=])|[^\\=])*)=(.*)")
_ESCAPED_NAME_CHAR = re.compile(r"\\([\\=])")
_CJK_KANA_CHAR = r"[\u3040-\u30ff\u3400-\u9fff\u3005\u30fc\uff66-\uff9f]"
_CJK_KANA_TERM = re.compile(rf"\s*{_CJK_KANA_CHAR}(?:{_CJK_KANA_CHAR}|\s)*")
_CJK_KANA_RUN = re.compile(rf"{_CJK_KANA_CHAR}+")
_HONORIFIC_SUFFIXES = (
    "さん", "ちゃん", "くん", "さま",
    "サン", "チャン", "クン", "サマ",
    "様", "殿", "先輩", "先生", "氏",
)
_SMALL_KANA = frozenset("ァィゥェォッャュョヮぁぃぅぇぉっゃゅょ")
_LOOKALIKE_PAIRS = (
    ("ー", "一"), ("ト", "卜"), ("タ", "夕"), ("ロ", "口"), ("カ", "力"),
    ("エ", "工"), ("ニ", "二"), ("ハ", "八"), ("チ", "千"), ("ノ", "丿"),
    ("ヒ", "匕"), ("ム", "厶"), ("メ", "乂"), ("リ", "刂"),
)
_KATAKANA_KANJI_LOOKALIKES = frozenset(
    pair for left_ch, right_ch in _LOOKALIKE_PAIRS for pair in ((left_ch, right_ch), (right_ch, left_ch))
)


def _is_hiragana(ch: str) -> bool:
    return ("\u3041" <= ch <= "\u3096") or ch in ("\u309d", "\u309e")


def _is_katakana(ch: str) -> bool:
    return ("\u30a1" <= ch <= "\u30fa") or ch in ("\u30fc", "\u30fd", "\u30fe")


def _valid_ocr_sub(ca: str, cb: str) -> bool:
    return (
        ca == cb
        or (_is_hiragana(ca) and _is_hiragana(cb))
        or (_is_katakana(ca) and _is_katakana(cb))
        or (ca, cb) in _KATAKANA_KANJI_LOOKALIKES
    )


def _valid_ocr_indel(ch: str, left_neighbor: str | None, right_neighbor: str | None) -> bool:
    if _is_hiragana(ch):
        return (
            (left_neighbor is not None and _is_hiragana(left_neighbor))
            or (right_neighbor is not None and _is_hiragana(right_neighbor))
        )
    if _is_katakana(ch):
        return (
            (left_neighbor is not None and (_is_katakana(left_neighbor) or left_neighbor == "一"))
            or (right_neighbor is not None and (_is_katakana(right_neighbor) or right_neighbor == "一"))
        )
    if ch == "一":
        return (
            (left_neighbor is not None and _is_katakana(left_neighbor))
            or (right_neighbor is not None and _is_katakana(right_neighbor))
        )
    return False


def _ocr_levenshtein(query: str, cand: str, max_dist: int) -> int:
    if query == cand:
        return 0
    limit = max_dist + 1
    if max_dist <= 0:
        return limit
    len_q = len(query)
    len_c = len(cand)
    if abs(len_q - len_c) > max_dist or len_q == 0 or len_c == 0:
        return limit
    if len_q > len_c and query.startswith(cand):
        extra = query[len_c:]
        if not all(ch == cand[-1] or ch in ("ー", "一") or ch in _SMALL_KANA for ch in extra):
            return limit
    prev = [limit] * (len_c + 1)
    prev[0] = 0
    for j in range(1, min(len_c, max_dist) + 1):
        if prev[j - 1] < limit and _valid_ocr_indel(
            cand[j - 1], cand[j - 2] if j > 1 else None, cand[j] if j < len_c else None,
        ):
            prev[j] = j
        else:
            break
    curr = [limit] * (len_c + 1)
    for i, cq in enumerate(query, start=1):
        lo = max(1, i - max_dist)
        hi = min(len_c, i + max_dist)
        curr[0] = (
            prev[0] + 1
            if (i <= max_dist and prev[0] < limit and _valid_ocr_indel(cq, None, cand[0]))
            else limit
        )
        if lo > 1:
            curr[lo - 1] = limit
        row_min = curr[0]
        prev_hi = i - 1 + max_dist
        for j in range(lo, hi + 1):
            cc = cand[j - 1]
            del_cost = (
                prev[j] + 1
                if (
                    j <= prev_hi
                    and prev[j] < limit
                    and _valid_ocr_indel(cq, cand[j - 1] if j > 0 else None, cand[j] if j < len_c else None)
                )
                else limit
            )
            ins_cost = (
                curr[j - 1] + 1
                if (
                    curr[j - 1] < limit
                    and _valid_ocr_indel(cc, cand[j - 2] if j > 1 else None, cand[j] if j < len_c else None)
                )
                else limit
            )
            if cq == cc:
                sub_cost = prev[j - 1]
            elif prev[j - 1] < limit and _valid_ocr_sub(cq, cc):
                sub_cost = prev[j - 1] + 1
            else:
                sub_cost = limit
            val = del_cost if del_cost < ins_cost else ins_cost
            if sub_cost < val:
                val = sub_cost
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return limit
        prev, curr = curr, prev
    result = prev[len_c]
    return result if result <= max_dist else limit


def normalize_name(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def _is_cjk_or_kana_term(text: str) -> bool:
    return bool(text) and _CJK_KANA_TERM.fullmatch(text) is not None


def _non_ws_len(text: str) -> int:
    return sum(not ch.isspace() for ch in text)


def _char_bag_l1_le(a: str, b: str, limit: int) -> bool:
    if abs(len(a) - len(b)) > limit:
        return False
    counts: dict[str, int] = {}
    for ch in a:
        counts[ch] = counts.get(ch, 0) + 1
    for ch in b:
        counts[ch] = counts.get(ch, 0) - 1
    total = 0
    for diff in counts.values():
        total += diff if diff >= 0 else -diff
        if total > limit:
            return False
    return True


def _levenshtein(a: str, b: str, max_dist: int) -> int:
    if a == b:
        return 0
    if max_dist <= 0:
        return max_dist + 1
    len_a = len(a)
    len_b = len(b)
    if abs(len_a - len_b) > max_dist:
        return max_dist + 1
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a
    if len_a > len_b:
        a, b = b, a
        len_a, len_b = len_b, len_a
    if max_dist == 1:
        if len_a == len_b:
            for i in range(len_a):
                if a[i] != b[i]:
                    return 1 if a[i + 1:] == b[i + 1:] else 2
            return 0
        for i in range(len_a):
            if a[i] != b[i]:
                return 1 if a[i:] == b[i + 1:] else 2
        return 1
    limit = max_dist + 1
    prev = list(range(len_b + 1))
    curr = [limit] * (len_b + 1)
    for i, ca in enumerate(a, start=1):
        lo = max(1, i - max_dist)
        hi = min(len_b, i + max_dist)
        curr[0] = i if i <= max_dist else limit
        if lo > 1:
            curr[lo - 1] = limit
        row_min = curr[0]
        prev_hi = i - 1 + max_dist
        for j in range(lo, hi + 1):
            cost = 0 if ca == b[j - 1] else 1
            del_cost = prev[j] + 1 if j <= prev_hi else limit
            ins_cost = curr[j - 1] + 1
            sub_cost = prev[j - 1] + cost
            val = del_cost if del_cost < ins_cost else ins_cost
            if sub_cost < val:
                val = sub_cost
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return limit
        prev, curr = curr, prev
    result = prev[len_b]
    return result if result <= max_dist else limit


def _storage() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    return base / APP_NAME / "speaker-names"


def game_dictionary_path(game_id: str) -> Path:
    if not _GAME_ID.fullmatch(game_id) or _DOS_DEVICE.fullmatch(game_id):
        raise ValueError("Invalid game dictionary ID.")
    return _storage() / f"{game_id}.json"


def window_game_id(pid: int) -> str | None:
    from core.window_capture import window_executable

    path = window_executable(pid)
    if path is None:
        return None
    key = ntpath.normcase(ntpath.normpath(str(path)))
    return f"window-{hashlib.sha256(key.encode('utf-8')).hexdigest()}"


def desktop_game_id(label: str) -> str:
    key = normalize_name(label)
    if not key:
        raise ValueError("Enter a game dictionary name.")
    return f"desktop-{hashlib.sha256(key.encode('utf-8')).hexdigest()}"


def list_game_dictionaries() -> tuple[tuple[str, str], ...]:
    catalog = []
    for path in _storage().glob("*.json"):
        try:
            payload = _read_payload(path)
        except (OSError, ValueError):
            continue
        catalog.append((path.stem, payload.get("label") or path.stem))
    return tuple(sorted(catalog, key=lambda pair: (pair[1].casefold(), pair[0])))


@dataclass(frozen=True)
class GameTerm:
    source: str
    target: str
    scope: str = "speaker"
    variants: tuple[str, ...] = ()


class SpeakerListError(ValueError):
    def __init__(self, line: int, reason: str):
        super().__init__(f"Invalid speaker list line {line}: {reason}")
        self.line = line
        self.reason = reason


def _escape_speaker_source(source: str) -> str:
    return source.replace("\\", "\\\\").replace("=", "\\=")


def _parse_speaker_list(text: str) -> dict[str, tuple[int, GameTerm]]:
    parsed = {}
    for line, row in enumerate(text.splitlines(), start=1):
        if not row.strip():
            continue
        match = _SPEAKER_ROW.fullmatch(row)
        if match is None:
            raise SpeakerListError(line, "separator")
        source, target = match.groups()
        source = _ESCAPED_NAME_CHAR.sub(r"\1", source.strip())
        target = target.strip()
        key = normalize_name(source)
        if not key or not target:
            raise SpeakerListError(line, "empty")
        if key in parsed:
            raise SpeakerListError(line, "duplicate")
        parsed[key] = line, GameTerm(source, target)
    return parsed


_INDEX_MIN_TERMS = 32


def _pair_index(candidates) -> dict[str, list[int]]:
    """Index three disjoint character pairs per fuzzy key (length >= 6)."""
    postings: dict[str, list[int]] = {}
    for i, (key, _, _) in enumerate(candidates):
        for start in (0, len(key) // 3, 2 * len(key) // 3):
            postings.setdefault(key[start:start + 2], []).append(i)
    return postings


def _shortlist(candidates, postings, text):
    # One edit can disrupt only one pair. Keep duplicate postings for keys
    # containing the same pair twice. False positives still go through the
    # existing matcher and the full ambiguity pool, in original priority order.
    seen, keep = set(), set()
    for pair in {text[i:i + 2] for i in range(len(text) - 1)}:
        for index in postings.get(pair, ()):
            if index in seen:
                keep.add(index)
            else:
                seen.add(index)
    if len(keep) == len(candidates):
        return candidates
    return (candidates[i] for i in sorted(keep))


@dataclass(frozen=True)
class _DictionaryState:
    entries: tuple[GameTerm, ...]
    revision: int
    speakers: dict[str, GameTerm]
    dialogue_forms: dict[str, tuple[str, GameTerm]]
    dialogue_pattern: re.Pattern[str] | None
    glossary_forms: dict[str, tuple[str, GameTerm]]
    glossary_pattern: re.Pattern[str] | None
    fuzzy_speakers: tuple[tuple[str, GameTerm], ...]
    fuzzy_dialogue: tuple[tuple[str, str, GameTerm], ...]
    fuzzy_glossary: tuple[tuple[str, str, GameTerm], ...]
    fuzzy_dialogue_pool: tuple[tuple[str, GameTerm], ...] = ()
    fuzzy_glossary_pool: tuple[tuple[str, GameTerm], ...] = ()

    # Each edit publishes a fresh state. Readers never mix revisions or scopes.
    @cached_property
    def dialogue_index(self):
        return _pair_index(self.fuzzy_dialogue)

    @cached_property
    def glossary_index(self):
        if self.fuzzy_glossary == self.fuzzy_dialogue:
            return self.dialogue_index
        return _pair_index(self.fuzzy_glossary)


class GameDictionary:
    def __init__(self, path: Path | None = None, *, label: str | None = None):
        self._path = path
        self._label = label
        self._write_lock = RLock()
        entries = ()
        if path is not None:
            try:
                payload = _read_payload(path)
            except FileNotFoundError:
                pass
            else:
                self._label = payload.get("label") or self._label
                entries = tuple(_read_term(row) for row in payload["entries"])
        self._state = _compile_terms(entries, revision=0)

    @property
    def entries(self) -> tuple[GameTerm, ...]:
        return self._state.entries

    @property
    def revision(self) -> int:
        return self._state.revision

    def replace(self, entries: Iterable[GameTerm]) -> None:
        with self._write_lock:
            state = _compile_terms(entries, revision=self.revision + 1)
            if self._path is not None:
                self._write(state.entries)
            self._state = state

    @property
    def is_saved(self) -> bool:
        return self._path is not None and self._path.is_file()

    def delete(self) -> None:
        with self._write_lock:
            state = _compile_terms((), revision=self.revision + 1)
            if self._path is not None:
                self._path.unlink(missing_ok=True)
            self._state = state

    def speaker(self, text: str) -> str | None:
        state = self._state
        key = normalize_name(text)
        term = state.speakers.get(key)
        if term is not None:
            return term.target
        key_len = len(key)
        if _non_ws_len(key) < 5 or not state.fuzzy_speakers or not _is_cjk_or_kana_term(key):
            return None
        best_dist: int | None = None
        best_targets: set[str] = set()
        for cand_key, cand_term in state.fuzzy_speakers:
            cand_len = len(cand_key)
            if abs(key_len - cand_len) > 1:
                continue
            if key.startswith(cand_key) and key[cand_len:] in _HONORIFIC_SUFFIXES:
                continue
            if cand_key.startswith(key) and cand_key[key_len:] in _HONORIFIC_SUFFIXES:
                continue
            if _mismatched_honorific_suffix(key, cand_key):
                continue
            min_len = key_len if key_len < cand_len else cand_len
            max_dist = 1 if min_len <= 7 else 2
            if best_dist is not None and max_dist > best_dist:
                max_dist = best_dist
            if not _char_bag_l1_le(key, cand_key, 2 * max_dist):
                continue
            dist = _ocr_levenshtein(key, cand_key, max_dist)
            if dist > max_dist:
                continue
            total_len = key_len + cand_len
            if (total_len - dist) / total_len < 0.85:
                continue
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_targets = {cand_term.target}
            elif dist == best_dist:
                best_targets.add(cand_term.target)
        return next(iter(best_targets)) if len(best_targets) == 1 else None

    def speaker_list_text(self) -> str:
        return "\n".join(
            f"{_escape_speaker_source(term.source)} = {term.target}"
            for term in self.entries if term.scope != "dialogue"
        )

    def replace_speaker_list(self, text: str) -> int:
        rows = _parse_speaker_list(text)
        with self._write_lock:
            entries = self.entries
            old_speakers = {normalize_name(term.source): term for term in entries if term.scope != "dialogue"}
            speakers = []
            shared = set()
            for key, (_, term) in rows.items():
                old = old_speakers.get(key)
                if old is not None:
                    for variant in old.variants:
                        other = rows.get(normalize_name(variant))
                        if other is not None:
                            raise SpeakerListError(other[0], "duplicate")
                    if old.scope == "both" and old.target == term.target:
                        shared.add(key)
                        term = replace(term, scope="both", variants=old.variants)
                    else:
                        term = replace(term, variants=old.variants)
                speakers.append(term)

            dialogue = [
                replace(term, scope="dialogue") for term in entries
                if term.scope == "dialogue" or (term.scope == "both" and normalize_name(term.source) not in shared)
            ]
            updated = (*speakers, *dialogue)
            if updated != entries or not self.is_saved:
                self.replace(updated)
        return len(rows)

    def dialogue(self, text: str, *, include_speaker_names: bool = False) -> tuple[tuple[str, str], ...]:
        state = self._state
        if include_speaker_names:
            forms = state.glossary_forms
            pattern = state.glossary_pattern
            fuzzy_candidates = state.fuzzy_glossary
            ambiguity_pool = state.fuzzy_glossary_pool
        else:
            forms = state.dialogue_forms
            pattern = state.dialogue_pattern
            fuzzy_candidates = state.fuzzy_dialogue
            ambiguity_pool = state.fuzzy_dialogue_pool
        if pattern is None:
            return ()
        normalized = normalize_name(text)
        matches: list[tuple[int, int, str, str]] = []
        covered: list[tuple[int, int]] = []
        for match in pattern.finditer(normalized):
            source, term = forms[match.group()]
            matches.append((match.start(), 0, source, term.target))
            covered.append(match.span())
        if fuzzy_candidates:
            segments = _uncovered_cjk_segments(normalized, covered)
            if segments:
                if len(fuzzy_candidates) >= _INDEX_MIN_TERMS:
                    index = state.glossary_index if include_speaker_names else state.dialogue_index
                    fuzzy_candidates = _shortlist(fuzzy_candidates, index, normalized)
                has_fuzzy = False
                for cand_key, _, term in fuzzy_candidates:
                    cand_len = len(cand_key)
                    min_win = cand_len - 1
                    mid = cand_len // 2
                    left_half = cand_key[:mid]
                    right_half = cand_key[mid:]
                    window_lengths = (cand_len, cand_len + 1, cand_len - 1)
                    next_segments: list[tuple[int, int]] = []
                    for seg_start, seg_end in segments:
                        seg_len = seg_end - seg_start
                        if seg_len < min_win:
                            next_segments.append((seg_start, seg_end))
                            continue
                        seg = normalized[seg_start:seg_end]
                        if left_half not in seg and right_half not in seg:
                            next_segments.append((seg_start, seg_end))
                            continue
                        selected = _find_fuzzy_dialogue_matches(
                            seg, cand_key, term.target, window_lengths, ambiguity_pool,
                        )
                        if not selected:
                            next_segments.append((seg_start, seg_end))
                            continue
                        has_fuzzy = True
                        cursor = 0
                        for win_start, win_end in selected:
                            abs_start = seg_start + win_start
                            matches.append((abs_start, 1, seg[win_start:win_end], term.target))
                            if win_start - cursor >= 5:
                                next_segments.append((seg_start + cursor, abs_start))
                            cursor = win_end
                        if seg_len - cursor >= 5:
                            next_segments.append((seg_start + cursor, seg_end))
                    segments = next_segments
                    if not segments:
                        break
                if has_fuzzy:
                    matches.sort(key=lambda item: (item[0], item[1]))
        found: dict[tuple[str, str], None] = {}
        for _, _, matched_source, target in matches:
            found[(matched_source, target)] = None
        return tuple(found)

    def confirm_speaker(self, source: str, target: str, include_dialogue: bool = False) -> None:
        key = normalize_name(source)
        target = target.strip()
        with self._write_lock:
            state = self._state
            speaker = state.speakers.get(key)
            dialogue_form = state.dialogue_forms.get(key)
            dialogue = dialogue_form[1] if dialogue_form else None
            entries = list(state.entries)

            if speaker is not None and speaker is dialogue:
                index = entries.index(speaker)
                if include_dialogue:
                    entries[index] = replace(speaker, target=target)
                elif target != speaker.target:
                    entries[index] = replace(speaker, target=target, scope="speaker")
                    entries.insert(index + 1, replace(speaker, scope="dialogue"))
            else:
                updated_speaker = replace(speaker, target=target) if speaker else GameTerm(source, target)
                if include_dialogue:
                    if dialogue is not None:
                        if dialogue == replace(updated_speaker, scope="dialogue", target=dialogue.target):
                            entries.remove(dialogue)
                            updated_speaker = replace(updated_speaker, scope="both")
                        else:
                            entries[entries.index(dialogue)] = replace(dialogue, target=target)
                    elif all(
                        normalize_name(form) not in state.dialogue_forms
                        for form in (updated_speaker.source, *updated_speaker.variants)
                    ):
                        updated_speaker = replace(updated_speaker, scope="both")
                    else:
                        entries.append(GameTerm(source, target, "dialogue"))
                if speaker is not None:
                    entries[entries.index(speaker)] = updated_speaker
                else:
                    entries.append(updated_speaker)

            if tuple(entries) != state.entries:
                self.replace(entries)

    def _write(self, entries: tuple[GameTerm, ...]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        pending = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._path.parent, delete=False) as stream:
                pending = Path(stream.name)
                json.dump({"label": self._label, "entries": [asdict(term) for term in entries]}, stream,
                          ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            pending.replace(self._path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)


def _compile_terms(entries: Iterable[GameTerm], revision: int) -> _DictionaryState:
    validated = []
    speakers = {}
    speaker_forms = {}
    dialogue_forms = {}
    for entry in entries:
        if not isinstance(entry, GameTerm) or entry.scope not in ("speaker", "dialogue", "both"):
            raise ValueError("Invalid game dictionary term or scope.")
        if not isinstance(entry.variants, (tuple, list)):
            raise ValueError("Game dictionary variants must be a sequence of names.")
        forms = {}
        for value in (entry.source, *entry.variants):
            key = normalize_name(value) if isinstance(value, str) else ""
            if not key:
                raise ValueError("Game dictionary source and variants must contain text.")
            forms.setdefault(key, " ".join(value.split()))
        target_clean = " ".join(entry.target.split()) if isinstance(entry.target, str) else ""
        if not target_clean:
            raise ValueError("Game dictionary target must contain text.")

        source, *variants = forms.values()
        term = GameTerm(source, target_clean, entry.scope, tuple(variants))
        validated.append(term)
        for key, form in forms.items():
            if term.scope in ("speaker", "both"):
                if key in speakers:
                    raise ValueError(f"Duplicate speaker name or variant: {form}")
                speakers[key] = term
                speaker_forms[key] = (form, term)
            if term.scope in ("dialogue", "both"):
                if key in dialogue_forms:
                    raise ValueError(f"Duplicate dialogue term or variant: {form}")
                dialogue_forms[key] = (form, term)

    glossary_forms = speaker_forms | dialogue_forms
    fuzzy_speakers = tuple(
        (key, term) for key, term in speakers.items()
        if _non_ws_len(key) >= 5 and _is_cjk_or_kana_term(key)
    )
    fuzzy_dialogue = _fuzzy_dialogue_candidates(dialogue_forms)
    fuzzy_glossary = _fuzzy_dialogue_candidates(glossary_forms)
    fuzzy_dialogue_pool = _fuzzy_ambiguity_pool(dialogue_forms)
    fuzzy_glossary_pool = _fuzzy_ambiguity_pool(glossary_forms)
    return _DictionaryState(
        tuple(validated), revision, speakers, dialogue_forms, _dialogue_pattern(dialogue_forms),
        glossary_forms, _dialogue_pattern(glossary_forms),
        fuzzy_speakers, fuzzy_dialogue, fuzzy_glossary,
        fuzzy_dialogue_pool, fuzzy_glossary_pool,
    )


def _fuzzy_dialogue_candidates(
    forms: dict[str, tuple[str, GameTerm]],
) -> tuple[tuple[str, str, GameTerm], ...]:
    candidates = [
        (key, form, term)
        for key, (form, term) in forms.items()
        if len(key) >= 6 and _is_cjk_or_kana_term(key)
    ]
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    return tuple(candidates)


def _fuzzy_ambiguity_pool(
    forms: dict[str, tuple[str, GameTerm]],
) -> tuple[tuple[str, GameTerm], ...]:
    return tuple(
        (key, term)
        for key, (_, term) in forms.items()
        if len(key) >= 4 and _is_cjk_or_kana_term(key)
    )


def _uncovered_cjk_segments(
    normalized: str,
    covered: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    cov_idx = 0
    cov_count = len(covered)
    for match in _CJK_KANA_RUN.finditer(normalized):
        run_start, run_end = match.span()
        if run_end - run_start < 5:
            continue
        while cov_idx < cov_count and covered[cov_idx][1] <= run_start:
            cov_idx += 1
        cursor = run_start
        idx = cov_idx
        while idx < cov_count and covered[idx][0] < run_end:
            cov_start, cov_end = covered[idx]
            if cov_start - cursor >= 5:
                segments.append((cursor, cov_start))
            if cov_end > cursor:
                cursor = cov_end
            idx += 1
        if run_end - cursor >= 5:
            segments.append((cursor, run_end))
    return segments


def _split_honorific_suffix(text: str) -> tuple[str, str | None]:
    for suffix in sorted(_HONORIFIC_SUFFIXES, key=len, reverse=True):
        if len(text) > len(suffix) and text.endswith(suffix):
            return text[:-len(suffix)], suffix
    return text, None


def _mismatched_honorific_suffix(query: str, cand: str) -> bool:
    q_stem, q_suffix = _split_honorific_suffix(query)
    c_stem, c_suffix = _split_honorific_suffix(cand)
    if q_suffix == c_suffix:
        return False
    return bool(q_stem and c_stem and _ocr_levenshtein(q_stem, c_stem, 1) <= 1)


def _has_stray_honorific_tail(segment: str, start: int, end: int, cand_key: str) -> bool:
    window = segment[start:end]
    if _mismatched_honorific_suffix(window, cand_key):
        return True
    c_stem, c_suffix = _split_honorific_suffix(cand_key)
    for suffix in _HONORIFIC_SUFFIXES:
        if window.endswith(suffix) and not cand_key.endswith(suffix):
            prefix = window[:-len(suffix)]
            if prefix and _ocr_levenshtein(prefix, cand_key, 1) <= 1:
                return True
        if cand_key.endswith(suffix) and not window.endswith(suffix):
            stem = cand_key[:-len(suffix)]
            if stem and _ocr_levenshtein(window, stem, 1) <= 1:
                return True
    if window:
        tail = segment[end - 1:]
        for suffix in _HONORIFIC_SUFFIXES:
            if len(suffix) > 1 and tail.startswith(suffix) and not cand_key.endswith(suffix):
                prefix = window[:-1]
                if prefix and (
                    _ocr_levenshtein(prefix, cand_key, 1) <= 1
                    or (c_suffix is not None and c_stem and _ocr_levenshtein(prefix, c_stem, 1) <= 1)
                ):
                    return True
    return False


def _is_ambiguous_dialogue_window(
    window: str,
    target: str,
    ambiguity_pool: tuple[tuple[str, GameTerm], ...],
) -> bool:
    win_len = len(window)
    for other_key, other_term in ambiguity_pool:
        if other_term.target == target:
            continue
        if abs(win_len - len(other_key)) > 1:
            continue
        if _char_bag_l1_le(window, other_key, 2) and _ocr_levenshtein(window, other_key, 1) <= 1:
            return True
    return False


def _find_fuzzy_dialogue_matches(
    segment: str,
    cand_key: str,
    target: str,
    window_lengths: tuple[int, int, int],
    ambiguity_pool: tuple[tuple[str, GameTerm], ...],
) -> list[tuple[int, int]]:
    seg_len = len(segment)
    first_ch = cand_key[0]
    last_ch = cand_key[-1]
    hits: list[tuple[int, int, int, int]] = []
    for length_rank, wlen in enumerate(window_lengths):
        if wlen > seg_len:
            continue
        limit = seg_len - wlen + 1
        for pos in range(limit):
            end = pos + wlen
            match_first = segment[pos] == first_ch
            match_last = segment[end - 1] == last_ch
            if not (match_first or match_last):
                continue
            window = segment[pos:end]
            if not _char_bag_l1_le(window, cand_key, 2):
                continue
            if _ocr_levenshtein(window, cand_key, 1) != 1:
                continue
            if _has_stray_honorific_tail(segment, pos, end, cand_key):
                continue
            endpoint_score = (1 if match_first else 0) + (1 if match_last else 0)
            hits.append((pos, end, endpoint_score, length_rank))
    if not hits:
        return []
    hits.sort(key=lambda item: (-item[2], item[3], item[0]))
    selected: list[tuple[int, int]] = []
    for start, end, _, _ in hits:
        if any(start < sel_end and sel_start < end for sel_start, sel_end in selected):
            continue
        selected.append((start, end))
    resolved = [
        (start, end)
        for start, end in selected
        if not _is_ambiguous_dialogue_window(segment[start:end], target, ambiguity_pool)
    ]
    resolved.sort(key=lambda span: span[0])
    return resolved


def _dialogue_pattern(forms):
    alternatives = [_dialogue_alternative(key) for key in sorted(forms, key=len, reverse=True)]
    return re.compile("|".join(alternatives)) if alternatives else None


def _dialogue_alternative(key: str) -> str:
    # Latin names use word boundaries, while Japanese names can touch particles.
    left = f"(?<!{_LATIN_WORD_CHARACTER})" if re.fullmatch(_LATIN_WORD_CHARACTER, key[0]) else ""
    right = f"(?!{_LATIN_WORD_CHARACTER})" if re.fullmatch(_LATIN_WORD_CHARACTER, key[-1]) else ""
    return left + re.escape(key) + right


def _read_payload(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise ValueError("Invalid game dictionary file.")
    if payload.get("label") is not None and not isinstance(payload["label"], str):
        raise ValueError("Invalid game dictionary label.")
    return payload


def _read_term(row) -> GameTerm:
    if not isinstance(row, dict) or "source" not in row or "target" not in row:
        raise ValueError("Invalid saved game dictionary term.")
    variants = row.get("variants", [])
    if not isinstance(variants, list):
        raise ValueError("Invalid saved game dictionary variants.")
    return GameTerm(row["source"], row["target"], row.get("scope", "speaker"), tuple(variants))
