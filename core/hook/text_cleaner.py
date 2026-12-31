"""Payload decoding, engine tag stripping, deduplication, and dialogue scoring for Frida hooks."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import groupby
import re
import struct
from typing import Any

from core.live.live_text_processing import strip_lone_surrogates


_JAPANESE_RE = re.compile(r"[\u3041-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3041-\u309f\u30a1-\u30fa]")
_KANJI_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]+")

_LINE_BREAK_RE = re.compile(r"[ \t]*(?:\\r\\n|\\n|\\?[\r\n]+)[ \t]*")
_REPEATED_QUOTE_RE = re.compile(r"(「[^「」]+」|『[^『』]+』)(?:\1)+")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[。！？])(?=[^。！？!?」』])")
_SIMPLIFIED_CHINESE_RE = re.compile(
    r"[这们说还无时复觉书语发见对岁进过边为从么东车长门问间闻风飞马鸟鱼爱现实样开关动话请谢认识让给经欢买卖亲热电气头脸]"
)

_RENPY_TAG_INNER = (
    r"(?:"
    r"(?:color|size|font|cps|a|alpha|outlinecolor)=[^{}]+"
    r"|/(?:color|size|font|cps|a|alpha|outlinecolor)"
    r"|(?:space|vspace|image)=[^{}]+"
    r"|(?:nw|w|p)(?:=[^{}]*)?"
    r"|/?(?:b|i|u|s)"
    r"|plain|fast"
    r")"
)
_RENPY_TOKEN_RE = re.compile(r"(\{\{)|\{" + _RENPY_TAG_INNER + r"\}", re.IGNORECASE)

_KIRIKIRI_R_RE = re.compile(r"\[r\]", re.IGNORECASE)
_KIRIKIRI_TAG_RE = re.compile(
    r"\[(?:"
    r"ruby\s+(?:[^\]]*\s)?text=(?:\"[^\"]*\"|'[^']*'|[^\]\s]+)(?:\s+[^\]]*)?"
    r"|wait\s+(?:[^\]]*\s)?time=[^\]]+"
    r"|font\s+[^\]]+"
    r"|resetfont|l|p|cm|er|np"
    r")\]",
    re.IGNORECASE,
)

_RGSS_CODE_RE = re.compile(r"\\(?:[cis]\[\d+\]|[.|!^><$])", re.IGNORECASE)

_NSCRIPTER_WAIT_OR_SPEED_RE = re.compile(r"!(?:sd|[sdw]\d+)", re.IGNORECASE)
_NSCRIPTER_COLOR_TAG_RE = re.compile(
    r"(?<![A-Za-z0-9])#[0-9a-fA-F]{6}(?![0-9a-fA-F](?:[0-9a-fA-F]|$|\s))"
)
_NSCRIPTER_RUBY_RE = re.compile(r"\(([^()\r\n/]{1,24})/([\u3040-\u30ff]{1,24})\)")
_PONSCRIPTER_STYLE_RE = re.compile(
    r"~(?:[ibudr]|=0|[+-]?\d+|%\d+|#[0-9a-fA-F]{6}|[xy][+-]?\d+)(?:\s+(?:[ibudr]|=0|[+-]?\d+|%\d+|#[0-9a-fA-F]{6}|[xy][+-]?\d+))*~",
    re.IGNORECASE,
)
_NSCRIPTER_TRAILING_CTRL_RE = re.compile(r"(?:[\\@_]+|\^@\^)$")
_NSCRIPTER_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)

_SOFTPAL_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SOFTPAL_TAG_RE = re.compile(r"<(?:(?:bkcolor|color|size)\s*=[^<>]*|/?(?:b|i|u))?>", re.IGNORECASE)

_EXHIBIT_RUBY_RE = re.compile(r"《([^《》:\r\n]{1,48}):[^《》:\r\n]{1,48}》")
_EXHIBIT_CTRL_TAG_RE = re.compile(
    r"\{/?(?:CH|POS|MOV|[CPLUISTWEV])(?::[^{}\r\n]*)?\}",
    re.IGNORECASE,
)

_ADVHD_RUBY_RE = re.compile(r"\{([^{}:;\r\n]{1,48})[:;][^{}:;\r\n]{1,48}\}")
_ADVHD_NL_RE = re.compile(r"(?:\\n|%N(?![a-z]))")
_ADVHD_CTRL_RE = re.compile(r"%(?:L[FCR]|X[A-Z]\d*|C[0-9A-Fa-f]{6}|[KP](?![a-z]))")

_BGI_RUBY_RE = re.compile(
    r"<(?:ruby|r)[^<>\r\n]{1,64}>([^<>\r\n]{1,64})</(?:ruby|r)>",
    re.IGNORECASE,
)
_BGI_CR_RE = re.compile(r"<cr\s*/?>", re.IGNORECASE)
_BGI_CTRL_TAG_RE = re.compile(
    r"</?(?:b|i|l|2x)\s*>"
    r"|</(?:c|fs)\s*>"
    r"|<c(?:[\s=:#+-]*[0-9a-fA-F,]+)?\s*>"
    r"|<(?:mx)?fs(?:[\s=:+-]*\d+)?\s*>"
    r"|<t(?:[\s=:]*\d+)\s*>"
    r"|<ev(?:\s*[\d:=,+-][^<>\r\n]*)?\s*>",
    re.IGNORECASE,
)

_CS2_RUBY_RE = re.compile(r"\[([^[\]/\r\n]{1,48})/[^[\]/\r\n]{1,48}\]")
_CS2_NL_RE = re.compile(r"\\[nr](?![A-Za-z])")
_CS2_CTRL_RE = re.compile(
    r"\\(?:pc|pl|pr|fn|wf|wp|tl|tr|tc|fr|fl)(?![A-Za-z]);?"
    r"|\\(?:fc|cl|c)[0-9a-fA-F]{1,8};?"
    r"|\\(?:f|s|w)[+-]?\d+(?:;|\b)?"
    r"|\\[@kp](?![A-Za-z])"
    r"|[\uffff\uf8f1-\uf8f3]"
)

_SIGLUS_NL_RE = re.compile(r"\\[nr](?![A-Za-z])")
_SIGLUS_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uffff\uf8f0-\uf8ff]")

_REALLIVE_NL_RE = re.compile(r"\\[nr](?![A-Za-z])")
_REALLIVE_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uffff]")

_YURIS_RUBY_ANGLE_RE = re.compile(r"≪([^≪≫／/\r\n]{1,48})[／/][^≪≫／/\r\n]{1,48}≫")
_YURIS_RUBY_DOUBLE_RE = re.compile(r"《([^《》／/\r\n]{1,48})[／/][^《》／/\r\n]{1,48}》")
_YURIS_NL_RE = re.compile(r"\\[nr](?![A-Za-z])")
_YURIS_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uffff]")
_YURIS_BRACKETED_SPEAKER_RE = re.compile(r"^【([^【】。！!\r\n]{1,24})】[ \t\r\n]*(.+)$", re.DOTALL)
_YURIS_INLINE_SPEAKER_RE = re.compile(
    r"^([^「」『』（）【】≪≫《》。、！!\r\n…]{1,24})([「『].+[」』])$",
    re.DOTALL,
)

_QLIE_RUBY_RE = re.compile(r"\[rb,([^,\[\]\r\n]{1,48}),[^\[\]\r\n]{0,64}\]", re.IGNORECASE)
_QLIE_ALIGN_TEXT_RE = re.compile(r"\[(?:pc|pr),([^\[\]\r\n]{1,64})\]", re.IGNORECASE)
_QLIE_NL_RE = re.compile(r"\[(?:nn?|r)(?:,-?\d+)?\]", re.IGNORECASE)
_QLIE_CTRL_TAG_RE = re.compile(
    r"\[(?:"
    r"(?:r?c|st|w)(?:,[^\[\]\r\n]*)?"
    r"|(?:r?f|r?s|r?pi|r?p|spd|cc|lim),[^\[\]\r\n]*"
    r")\]",
    re.IGNORECASE,
)
_QLIE_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uffff]")

_MAJIRO_NL_RE = re.compile(r"\\[nr](?![A-Za-z])")
_MAJIRO_ESC_CTRL_RE = re.compile(r"\\[wkpf](?![A-Za-z])")
_MAJIRO_HEX_CMD_RE = re.compile(r"(?:[col]0x[0-9a-fA-F]{8}0x[0-9a-fA-F]{8}|[st]0x[0-9a-fA-F]{8})")
_MAJIRO_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uffff]")
_MAJIRO_BRACKETED_SPEAKER_RE = re.compile(
    r"^【([^【】。！!\r\n]{1,32})】(?:※[^「『（\r\n]{1,24})?[ \t\r\n]*(.+)$",
    re.DOTALL,
)
_MAJIRO_INLINE_SPEAKER_RE = re.compile(
    r"^([^「」『』（）【】≪≫《》。、！!\r\n…]{1,20})([「『].+[」』])$",
    re.DOTALL,
)

_LUCASYSTEM_RUBY_RE = re.compile(
    r"\$\[([^\r\n$]*(?:\$(?!\[|/|\]|\$)[^\r\n$]*)*)\$/.*?\$\]"
)
_LUCASYSTEM_GROUP_RE = re.compile(
    r"\$\[([^\r\n$]*(?:\$(?!\[|/|\]|\$)[^\r\n$]*)*)\$\]"
)
_LUCASYSTEM_BRACKET_TAG_RE = re.compile(
    r"\[\$(?:lang|[CSAeKs])\([^)\r\n]*\)\]",
    re.IGNORECASE,
)
_LUCASYSTEM_NL_RE = re.compile(r"\$[dn]")
_LUCASYSTEM_CTRL_TAG_RE = re.compile(
    r"\$lang\([^)\r\n]*\)"
    r"|\$C\[\]"
    r"|\$[CSAeKs<>]\([^)\r\n]*\)"
    r"|\$[AI]\d+"
    r"|\$[wW]\d*"
    r"|\$[btTjL?!]"
)
_LUCASYSTEM_PCT_CTRL_RE = re.compile(r"(?<![0-9])%[DkK](?![A-Za-z0-9])")
_LUCASYSTEM_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uffff]")
_LUCASYSTEM_PUNCT_TRANS = str.maketrans(
    {
        "\u275d": "“",
        "\u275e": "”",
        "\u275b": "‘",
        "\u275c": "’",
        "\ufe63": "-",
        "\u00a0": " ",
    }
)
_LUCASYSTEM_SPEAKER_PREFIX_RE = re.compile(
    r"^@?【([^【】。！？\r\n]{1,32})】[ \t\r\n]*(.+)$",
    re.DOTALL,
)

_NEXAS_AT_SENTINEL = "\ufdd2"
_NEXAS_RUBY_RE = re.compile(r"@r([^@\r\n]{1,64})@[^@\r\n]{1,64}@")
_NEXAS_NL_RE = re.compile(r"@n(?![A-Za-z0-9_])")
_NEXAS_CTRL_TAG_RE = re.compile(
    r"@[vVhH][A-Za-z0-9_]+(?![A-Za-z0-9_]|\.[A-Za-z])"
    r"|@c(?:[0-9a-fA-F]{6}|\d+)(?![A-Za-z0-9_])"
    r"|@[twsmfiob]\d+(?![A-Za-z0-9_])"
    r"|@[kepadgl+-](?![A-Za-z0-9_])"
)
_NEXAS_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uffff]")

_CMVS_ESC_LBRACE = "\ufdd3"
_CMVS_ESC_RBRACE = "\ufdd4"
_CMVS_ESC_QUOTE = "\ufdd5"
_CMVS_ESC_PERCENT = "\ufdd6"
_CMVS_ESC_BSLASH = "\ufdd7"
_CMVS_RUBY_RE = re.compile(r"\{([^{}/\r\n]{1,64})/[^{}\r\n]{1,64}\}")
_CMVS_NL_RE = re.compile(r"\\n(?![A-Za-z0-9_])")
_CMVS_CTRL_TAG_RE = re.compile(r"\\w[cs]|\\[ct](?![a-z])")
_CMVS_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uffff]")

_SYSTEMNNN_HASH_SENTINEL = "\ufdd8"
_SYSTEMNNN_RUBY_RE = re.compile(r"#［[^］\r\n]{1,64}］")
_SYSTEMNNN_STYLE_TAG_RE = re.compile(
    r"#[０-９白黒赤青緑黄橙桃紫灰水茶空金銀大小中特元戻強弱太細終]"
)
_SYSTEMNNN_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uffff]")

_TMP_SIMPLE_TAGS = (
    r"b|i|u|s|sup|sub|nobr|allcaps|smallcaps|lowercase|uppercase|page|strikethrough"
)
_TMP_PARAM_TAGS = (
    r"color|size|alpha|mark|cspace|mspace|line-height|line-indent|margin|pos|space"
    r"|voffset|width|indent|align|font|font-weight|material|sprite|link|gradient"
    r"|rotate|scale|style"
)
_TMP_TAG_RE = re.compile(
    r"<#[0-9a-fA-F]{3,8}>"
    r"|</(?:" + _TMP_SIMPLE_TAGS + r"|" + _TMP_PARAM_TAGS + r")\s*>"
    r"|<(?:(?:" + _TMP_SIMPLE_TAGS + r")(?:\s*/?|=[^<>]*|\s+[A-Za-z_:][\w:.-]*\s*=[^<>]*)"
    r"|(?:" + _TMP_PARAM_TAGS + r")(?:\s+[^<>]*|=[^<>]*)?/?)>",
    re.IGNORECASE,
)

_STARDEW_PORTRAIT_CMD_RE = re.compile(r"\$(?:h|s|u|l|a|e|k|q|r)(?=$|[\s#$^])")
_STARDEW_PAGE_BREAK_RE = re.compile(
    r"[ \t]*(?:(?:#\$e#|#?\$b(?:#|(?=$|[\s#$^])))[ \t]*)+"
)

_GODOT_LB_SENTINEL = "\ufdd0"
_GODOT_RB_SENTINEL = "\ufdd1"
_GODOT_LB_RE = re.compile(r"\[lb\]", re.IGNORECASE)
_GODOT_RB_RE = re.compile(r"\[rb\]", re.IGNORECASE)
_GODOT_IMG_RE = re.compile(r"\[img(?:\s+[^\]]*|=[^\]]*)?\].*?\[/img\]", re.IGNORECASE | re.DOTALL)
_GODOT_BBCODE_RE = re.compile(
    r"\[/?(?:b|i|u|s|code|center|left|right|fill|indent|ul|ol|p|br)\]"
    r"|\[(?:p|ul|ol)(?:\s+[A-Za-z_]\w*\s*=[^\]]*)+\]"
    r"|\[/?(?:"
    r"color|bgcolor|fgcolor|font|font_size|outline_size|outline_color"
    r"|url|hint|wave|tornado|shake|fade|rainbow|pulse|cell|table"
    r"|dropcap|opentype_features"
    r")(?:=[^\]]*|\s+[^\]]*)?\]",
    re.IGNORECASE,
)

_BRACKETED_SPEAKER_RE = re.compile(r"^【([^【】。！？\r\n]{1,24})】[ \t\r\n]*(.+)$", re.DOTALL)

_ASCII_PUNCT_OR_DIGITS_RE = re.compile(r"^[0-9\s!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]+$")
_HEX_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]+(?:\s+0x[0-9a-fA-F]+)*$", re.IGNORECASE)
_FPS_TELEMETRY_RE = re.compile(
    r"^(?:\d+(?:\.\d+)?\s*(?:fps|ms|hz)|fps\s*[:=]?\s*\d+(?:\.\d+)?|\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)$",
    re.IGNORECASE,
)
_WINDOWS_PATH_RE = re.compile(
    r"^(?:[A-Za-z]:[\\/][^\r\n「」『』]+|\\\\[^\s\\/]+[\\/][^\r\n「」『』]+)$"
)
_ASSET_EXTENSIONS = (
    r"png|jpe?g|bmp|gif|webp|tga|dds|psd|svg|ico"
    r"|avi|mp4|webm|ogv|wmv|mpe?g|mov"
    r"|ttf|otf|ttc|woff2?"
    r"|ogg|wav|mp3|flac|opus|m4a|aac|wma|midi?|pcm"
    r"|xp3|pfs|ast|ks|tjs|asd|scn|psb|rpym?c?|rpa"
    r"|rgss(?:ad|[23]a)|rxdata|rvdata2?"
    r"|json|ya?ml|xml|ini|cfg|conf|toml|csv|tsv|txt|log"
    r"|dat|bin|pak|arc|nsa|sar|cpk|pck|vfs|ypf|int|hg3|cst"
    r"|luac?|js|py[cod]?|dll|exe|so|pdb|hlsl|glsl|shader|fx|save?"
)
_ASSET_OR_SCRIPT_FILE_RE = re.compile(
    r"^[\w.\-/\\]*[\w\-]\.(?:" + _ASSET_EXTENSIONS + r")$",
    re.IGNORECASE,
)
_POSIX_ASSET_PATH_RE = re.compile(
    r"^(?:\.\.?[\\/][A-Za-z0-9_.\-/\\]+|/[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)+|[A-Za-z0-9_.\-]+(?:[\\/][A-Za-z0-9_.\-]+){2,})$"
)
_ASCII_IDENT_TOKEN_RE = re.compile(r"^[A-Za-z0-9_]+$")
_LOWER_CAMEL_OR_HUNGARIAN_RE = re.compile(r"^[a-z]+[A-Z][A-Za-z0-9]*$")
_PASCAL_IDENT_RE = re.compile(r"^[A-Z][a-z]{2,}[A-Z][A-Za-z0-9]*$")

_UI_UPPER_TOKENS = frozenset(
    {
        "SAVE",
        "LOAD",
        "AUTO",
        "SKIP",
        "CONFIG",
        "TITLE",
        "LOG",
        "BACK",
        "START",
        "EXIT",
        "QUIT",
        "MENU",
        "SYSTEM",
        "OPTION",
        "OPTIONS",
        "PREFS",
        "HISTORY",
        "GALLERY",
        "EXTRA",
        "CG",
        "BGM",
        "SE",
        "VOICE",
        "YES",
        "NO",
        "OK",
        "CANCEL",
        "CLOSE",
        "RETURN",
        "NEXT",
        "PREV",
        "NEW GAME",
        "CONTINUE",
    }
)
_UI_LOWER_TOKENS = frozenset(token.casefold() for token in _UI_UPPER_TOKENS)
_SENTENCE_PUNCT_CHARS = frozenset("。！？…‥!?")
_DIALOGUE_QUOTE_PAIRS = (("「", "」"), ("『", "』"), ("“", "”"))
_DIALOGUE_QUOTE_CHARS = frozenset("「」『』“”")


@dataclass(frozen=True)
class CleanedHookEvent:
    stream: str
    hook: str
    label: str
    speaker: str
    text: str
    auto_select: bool
    priority: int


def _sanitize_decoded(text: str) -> str:
    return strip_lone_surrogates(text).replace("\x00", "")


def _decode_utf16le(data: bytes) -> str:
    if data.startswith(b"\xff\xfe"):
        data = data[2:]
    try:
        return _sanitize_decoded(data.decode("utf-16-le", errors="surrogatepass"))
    except UnicodeDecodeError:
        if len(data) % 2 == 1 and data[-1] == 0:
            return _sanitize_decoded(data[:-1].decode("utf-16-le", errors="surrogatepass"))
        return _sanitize_decoded(data.decode("utf-16-le", errors="replace"))


def _decode_utf16(data: bytes) -> str:
    if data.startswith(b"\xfe\xff"):
        body = data[2:]
        try:
            return _sanitize_decoded(body.decode("utf-16-be", errors="surrogatepass"))
        except UnicodeDecodeError:
            return _sanitize_decoded(body.decode("utf-16-be", errors="replace"))
    return _decode_utf16le(data)


def _decode_utf8_lenient(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    try:
        return _sanitize_decoded(data.decode("utf-8", errors="surrogatepass"))
    except UnicodeDecodeError:
        return _sanitize_decoded(data.decode("utf-8", errors="replace"))


def _decode_utf32le(data: bytes) -> str:
    aligned_len = (len(data) // 4) * 4
    if aligned_len <= 0:
        return ""
    chars: list[str] = []
    for idx, (cp,) in enumerate(struct.iter_unpack("<I", memoryview(data)[:aligned_len])):
        if cp == 0:
            break
        if idx == 0 and cp == 0x0000FEFF:
            continue
        if cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
            continue
        chars.append(chr(cp))
    return _sanitize_decoded("".join(chars))


def _has_interior_utf16le_nuls(data: bytes) -> bool:
    if len(data) < 4 or len(data) % 2 != 0:
        return False
    end = len(data)
    while end >= 2 and data[end - 2] == 0 and data[end - 1] == 0:
        end -= 2
    trimmed = data[:end]
    if len(trimmed) < 4:
        return False
    interior_ascii_le = 0
    for idx in range(0, len(trimmed), 2):
        lo = trimmed[idx]
        hi = trimmed[idx + 1]
        if lo == 0 and hi != 0:
            return False
        if lo != 0 and hi == 0 and idx < len(trimmed) - 2:
            interior_ascii_le += 1
    return interior_ascii_le >= 1


def _has_utf16le_nul_signal(data: bytes) -> bool:
    if len(data) < 2 or len(data) % 2 != 0:
        return False
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return True
    if any(data[idx] != 0 and data[idx + 1] == 0 for idx in range(0, len(data), 2)):
        return True
    return len(data) >= 4 and data.endswith(b"\x00\x00") and any(b != 0 for b in data[:-2])


def _has_control_or_pua_mojibake(decoded: str) -> bool:
    body = decoded.rstrip("\x00")
    if "\x00" in body:
        return True
    for ch in body:
        code = ord(ch)
        if (
            (0x01 <= code <= 0x08)
            or (0x0B <= code <= 0x0C)
            or (0x0E <= code <= 0x1F)
            or (0x7F <= code <= 0x9F)
            or (0xE000 <= code <= 0xF8FF)
        ):
            return True
    return False


def decode_payload(raw_bytes: bytes, encoding: str = "auto") -> str:
    data = bytes(raw_bytes)
    if not data:
        return ""
    norm_enc = (encoding or "auto").strip().lower().replace("_", "-")
    if norm_enc in ("utf-32-le", "utf32le", "utf-32le", "utf-32", "utf32"):
        return _decode_utf32le(data)
    if norm_enc in ("utf-16-le", "utf16le", "utf-16le"):
        return _decode_utf16le(data)
    if norm_enc in ("utf-16", "utf16"):
        return _decode_utf16(data)
    if norm_enc in ("utf-8", "utf8", "utf-8-sig"):
        return _decode_utf8_lenient(data)
    if norm_enc in ("cp932", "shift-jis", "sjis", "ms932"):
        return _sanitize_decoded(data.decode("cp932", errors="replace"))

    # "auto" mode
    if data.startswith(b"\xef\xbb\xbf"):
        try:
            decoded_bom_utf8 = data[3:].decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            decoded_bom_utf8 = None
        if decoded_bom_utf8 is not None and not _has_control_or_pua_mojibake(decoded_bom_utf8):
            return _sanitize_decoded(decoded_bom_utf8)

    if data.startswith((b"\xff\xfe", b"\xfe\xff")) or _has_interior_utf16le_nuls(data):
        return _decode_utf16(data)

    try:
        decoded_utf8 = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        decoded_utf8 = None
    if decoded_utf8 is not None and not _has_control_or_pua_mojibake(decoded_utf8):
        return _sanitize_decoded(decoded_utf8)

    try:
        decoded_cp932 = data.decode("cp932", errors="strict")
    except UnicodeDecodeError:
        decoded_cp932 = None
    if decoded_cp932 is not None and not _has_control_or_pua_mojibake(decoded_cp932):
        return _sanitize_decoded(decoded_cp932)

    if len(data) % 2 == 0 and _has_utf16le_nul_signal(data):
        return _decode_utf16le(data)

    return _sanitize_decoded(data.decode("utf-8", errors="replace"))


def _strip_renpy_tags(text: str) -> str:
    return _RENPY_TOKEN_RE.sub(lambda match: "{" if match.group(1) else "", text)


def _strip_stardew_commands(text: str) -> str:
    cleaned = _STARDEW_PORTRAIT_CMD_RE.sub("", text)

    def _replace_break(match: re.Match[str]) -> str:
        start, end = match.start(), match.end()
        if start == 0 or end == len(cleaned):
            return ""
        if cleaned[start - 1] in "\r\n" or cleaned[end] in "\r\n":
            return ""
        return " "

    return _STARDEW_PAGE_BREAK_RE.sub(_replace_break, cleaned)


def _strip_godot_tags(text: str) -> str:
    out = _GODOT_LB_RE.sub(_GODOT_LB_SENTINEL, text)
    out = _GODOT_RB_RE.sub(_GODOT_RB_SENTINEL, out)
    out = _GODOT_IMG_RE.sub("", out)
    out = _GODOT_BBCODE_RE.sub("", out)
    return out.replace(_GODOT_LB_SENTINEL, "[").replace(_GODOT_RB_SENTINEL, "]")


def _strip_nscripter_tags(text: str) -> str:
    out = text.translate(_NSCRIPTER_LIGATURES)
    out = _PONSCRIPTER_STYLE_RE.sub("", out)
    out = _NSCRIPTER_WAIT_OR_SPEED_RE.sub("", out)
    out = _NSCRIPTER_COLOR_TAG_RE.sub("", out)
    out = _NSCRIPTER_RUBY_RE.sub(r"\1", out)
    cleaned_lines: list[str] = []
    for line in out.splitlines():
        stripped = line.rstrip()
        if stripped.startswith("^") and len(stripped) > 1:
            stripped = stripped[1:]
        stripped = _NSCRIPTER_TRAILING_CTRL_RE.sub("", stripped)
        cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines)


def _strip_softpal_tags(text: str) -> str:
    out = _SOFTPAL_BR_RE.sub("\n", text)
    return _SOFTPAL_TAG_RE.sub("", out)


def _strip_exhibit_tags(text: str) -> str:
    out = _EXHIBIT_RUBY_RE.sub(r"\1", text)
    return _EXHIBIT_CTRL_TAG_RE.sub("", out)


def _strip_advhd_tags(text: str) -> str:
    out = _ADVHD_RUBY_RE.sub(r"\1", text)
    out = _ADVHD_NL_RE.sub("\n", out)
    return _ADVHD_CTRL_RE.sub("", out)


def _strip_bgi_tags(text: str) -> str:
    out = _BGI_CR_RE.sub("\n", text)
    out = _BGI_CTRL_TAG_RE.sub("", out)
    return _BGI_RUBY_RE.sub(r"\1", out)


def _strip_catsystem2_tags(text: str) -> str:
    out = _CS2_RUBY_RE.sub(r"\1", text)
    out = _CS2_NL_RE.sub("\n", out)
    return _CS2_CTRL_RE.sub("", out)


def _strip_siglus_tags(text: str) -> str:
    out = _SIGLUS_NL_RE.sub("\n", text)
    return _SIGLUS_CTRL_RE.sub("", out)


def _strip_reallive_tags(text: str) -> str:
    out = _REALLIVE_NL_RE.sub("\n", text)
    return _REALLIVE_CTRL_RE.sub("", out)


def _strip_yuris_tags(text: str) -> str:
    out = _YURIS_RUBY_ANGLE_RE.sub(r"\1", text)
    out = _YURIS_RUBY_DOUBLE_RE.sub(r"\1", out)
    out = _YURIS_NL_RE.sub("\n", out)
    return _YURIS_CTRL_RE.sub("", out)


def _normalize_yuris_display_speaker(raw_name: str) -> str:
    name = raw_name.strip()
    if not name:
        return ""
    if "／" in name:
        name = name.split("／", 1)[0].strip()
    elif "/" in name:
        name = name.split("/", 1)[0].strip()
    return name


def _split_yuris_speaker_and_dialogue(speaker: str, text: str) -> tuple[str, str]:
    base_speaker, base_text = split_speaker_and_dialogue(speaker, text)
    if base_speaker:
        return _normalize_yuris_display_speaker(base_speaker), base_text

    bracket_match = _YURIS_BRACKETED_SPEAKER_RE.match(base_text)
    if bracket_match is not None:
        raw_prefix = bracket_match.group(1).strip()
        remaining = bracket_match.group(2).strip()
        display = _normalize_yuris_display_speaker(raw_prefix)
        if display and remaining and (
            ("？" not in display and "?" not in display)
            or set(display).issubset({"？", "?"})
        ):
            return display, remaining

    match = _YURIS_INLINE_SPEAKER_RE.match(base_text)
    if match is None:
        return "", base_text
    prefix = match.group(1).strip()
    dialogue = match.group(2).strip()
    if not prefix or not dialogue:
        return "", base_text
    if (dialogue[0] == "「" and dialogue[-1] != "」") or (
        dialogue[0] == "『" and dialogue[-1] != "』"
    ):
        return "", base_text
    display = _normalize_yuris_display_speaker(prefix)
    if not display:
        return "", base_text
    # Allow pure mystery nameplates like "？？？"/"???", but reject sentences ending in "?" before quotes.
    if ("？" in display or "?" in display) and not set(display).issubset({"？", "?"}):
        return "", base_text
    return display, dialogue


def _strip_qlie_tags(text: str) -> str:
    out = _QLIE_RUBY_RE.sub(r"\1", text)
    out = _QLIE_ALIGN_TEXT_RE.sub(r"\1", out)
    out = _QLIE_NL_RE.sub("\n", out)
    out = _QLIE_CTRL_TAG_RE.sub("", out)
    return _QLIE_CTRL_CHARS_RE.sub("", out)


def _normalize_qlie_display_speaker(raw_name: str) -> str:
    name = raw_name.strip()
    if not name:
        return ""
    if name.startswith("【") and name.endswith("】") and len(name) > 2:
        name = name[1:-1].strip()
    for sep in ("＠", "@"):
        if sep in name:
            before, after = name.split(sep, 1)
            name = after.strip() or before.strip()
            break
    if name.startswith("【") and name.endswith("】") and len(name) > 2:
        name = name[1:-1].strip()
    return name


def _strip_majiro_tags(text: str) -> str:
    out = _MAJIRO_NL_RE.sub("\n", text)
    out = _MAJIRO_ESC_CTRL_RE.sub("", out)
    out = _MAJIRO_HEX_CMD_RE.sub("", out)
    return _MAJIRO_CTRL_CHARS_RE.sub("", out)


def _split_majiro_speaker_and_dialogue(speaker: str, text: str) -> tuple[str, str]:
    clean_speaker = speaker.strip()
    clean_text = text.strip()
    if clean_speaker:
        if clean_speaker.startswith("【") and "】" in clean_speaker:
            inner = clean_speaker.split("】", 1)[0][1:].strip()
            if inner:
                clean_speaker = inner
        return clean_speaker, clean_text

    bracket_match = _MAJIRO_BRACKETED_SPEAKER_RE.match(clean_text)
    if bracket_match is not None:
        extracted = bracket_match.group(1).strip()
        remaining = bracket_match.group(2).strip()
        if extracted and remaining and (
            ("？" not in extracted and "?" not in extracted)
            or set(extracted).issubset({"？", "?"})
        ):
            return extracted, remaining

    inline_match = _MAJIRO_INLINE_SPEAKER_RE.match(clean_text)
    if inline_match is not None:
        prefix = inline_match.group(1).strip()
        dialogue = inline_match.group(2).strip()
        if prefix and dialogue:
            if (dialogue[0] == "「" and dialogue[-1] == "」") or (
                dialogue[0] == "『" and dialogue[-1] == "』"
            ):
                if ("？" not in prefix and "?" not in prefix) or set(prefix).issubset({"？", "?"}):
                    return prefix, dialogue

    return "", clean_text


def _strip_lucasystem_tags(text: str) -> str:
    out = _LUCASYSTEM_RUBY_RE.sub(r"\1", text)
    out = _LUCASYSTEM_GROUP_RE.sub(r"\1", out)
    out = _LUCASYSTEM_BRACKET_TAG_RE.sub("", out)
    out = _LUCASYSTEM_NL_RE.sub("\n", out)
    out = _LUCASYSTEM_CTRL_TAG_RE.sub("", out)
    out = _LUCASYSTEM_PCT_CTRL_RE.sub("", out)
    out = out.translate(_LUCASYSTEM_PUNCT_TRANS)
    return _LUCASYSTEM_CTRL_CHARS_RE.sub("", out)


def _split_lucasystem_speaker_and_dialogue(speaker: str, text: str) -> tuple[str, str]:
    clean_speaker = speaker.strip()
    clean_text = text.strip()
    if clean_speaker:
        if clean_speaker.startswith("@"):
            clean_speaker = clean_speaker[1:].strip()
        if clean_speaker.startswith("【") and clean_speaker.endswith("】") and len(clean_speaker) > 2:
            clean_speaker = clean_speaker[1:-1].strip()
        return clean_speaker, clean_text

    match = _LUCASYSTEM_SPEAKER_PREFIX_RE.match(clean_text)
    if match is not None:
        extracted = match.group(1).strip()
        remaining = match.group(2).strip()
        if extracted and remaining:
            return extracted, remaining
    return "", clean_text


def _strip_nexas_tags(text: str) -> str:
    out = _NEXAS_RUBY_RE.sub(r"\1", text)
    out = out.replace("@@", _NEXAS_AT_SENTINEL)
    out = _NEXAS_NL_RE.sub("\n", out)
    out = _NEXAS_CTRL_TAG_RE.sub("", out)
    out = out.replace(_NEXAS_AT_SENTINEL, "@")
    return _NEXAS_CTRL_CHARS_RE.sub("", out)


def _normalize_nexas_speaker(raw_name: str) -> str:
    name = raw_name.strip()
    if not name:
        return ""
    if name.startswith("【") and name.endswith("】") and len(name) > 2:
        name = name[1:-1].strip()
    if "＠" in name:
        before, after = name.split("＠", 1)
        name = after.strip() or before.strip()
    elif "@" in name and not name.startswith("@") and name.count("@") == 1:
        before, after = name.split("@", 1)
        if before.strip() and after.strip() and after.strip() not in ("n", "k", "e", "p", "a", "d", "g", "l", "+", "-"):
            name = after.strip()
    name = _strip_nexas_tags(name).strip()
    if name.startswith("【") and name.endswith("】") and len(name) > 2:
        name = name[1:-1].strip()
    return name


def _strip_cmvs_tags(text: str) -> str:
    out = (
        text.replace(r"\{", _CMVS_ESC_LBRACE)
        .replace(r"\}", _CMVS_ESC_RBRACE)
        .replace(r'\"', _CMVS_ESC_QUOTE)
        .replace(r"\%", _CMVS_ESC_PERCENT)
        .replace(r"\@", _CMVS_ESC_BSLASH)
    )
    out = _CMVS_RUBY_RE.sub(r"\1", out)
    out = _CMVS_NL_RE.sub("\n", out)
    out = _CMVS_CTRL_TAG_RE.sub("", out)
    out = (
        out.replace(_CMVS_ESC_LBRACE, "{")
        .replace(_CMVS_ESC_RBRACE, "}")
        .replace(_CMVS_ESC_QUOTE, '"')
        .replace(_CMVS_ESC_PERCENT, "%")
        .replace(_CMVS_ESC_BSLASH, "\\")
    )
    return _CMVS_CTRL_CHARS_RE.sub("", out)


def _normalize_cmvs_speaker(raw_name: str) -> str:
    name = _strip_cmvs_tags(raw_name).strip()
    if not name:
        return ""
    if name.startswith("【") and name.endswith("】") and len(name) > 2:
        name = name[1:-1].strip()
    return name


def _strip_systemnnn_tags(text: str) -> str:
    out = text.replace("##", _SYSTEMNNN_HASH_SENTINEL)
    out = _SYSTEMNNN_RUBY_RE.sub("", out)
    out = out.replace("#改", "\n")
    out = _SYSTEMNNN_STYLE_TAG_RE.sub("", out)
    out = out.replace(_SYSTEMNNN_HASH_SENTINEL, "#")
    return _SYSTEMNNN_CTRL_CHARS_RE.sub("", out)


def _normalize_systemnnn_speaker(raw_name: str) -> str:
    name = _strip_systemnnn_tags(raw_name).strip()
    if not name:
        return ""
    if name.startswith("【") and name.endswith("】") and len(name) > 2:
        name = name[1:-1].strip()
    return name


def strip_engine_tags(text: str, engine_id: str) -> str:
    if not text:
        return ""
    eid = (engine_id or "auto").strip().lower()
    if eid == "renpy":
        return _strip_renpy_tags(text)
    if eid == "auto":
        if any(match.group(1) is None for match in _RENPY_TOKEN_RE.finditer(text)):
            return _strip_renpy_tags(text)
        return text
    if eid in ("kirikiri", "kirikiriz", "krkr", "krkrz"):
        converted = _KIRIKIRI_R_RE.sub("\n", text)
        return _KIRIKIRI_TAG_RE.sub("", converted)
    if eid in ("rgss", "rgss1", "rgss2", "rgss3"):
        return _RGSS_CODE_RE.sub("", text)
    if eid == "nscripter":
        return _strip_nscripter_tags(text)
    if eid == "softpal":
        return _strip_softpal_tags(text)
    if eid == "exhibit":
        return _strip_exhibit_tags(text)
    if eid == "advhd":
        return _strip_advhd_tags(text)
    if eid == "bgi":
        return _strip_bgi_tags(text)
    if eid == "catsystem2":
        return _strip_catsystem2_tags(text)
    if eid == "siglus":
        return _strip_siglus_tags(text)
    if eid == "reallive":
        return _strip_reallive_tags(text)
    if eid == "yuris":
        return _strip_yuris_tags(text)
    if eid == "qlie":
        return _strip_qlie_tags(text)
    if eid == "majiro":
        return _strip_majiro_tags(text)
    if eid == "lucasystem":
        return _strip_lucasystem_tags(text)
    if eid == "nexas":
        return _strip_nexas_tags(text)
    if eid == "cmvs":
        return _strip_cmvs_tags(text)
    if eid == "systemnnn":
        return _strip_systemnnn_tags(text)
    if eid == "webview":
        return _RGSS_CODE_RE.sub("", _TMP_TAG_RE.sub("", text))
    if eid in ("unity", "unreal"):
        return _TMP_TAG_RE.sub("", text)
    if eid == "dotnet":
        return _strip_stardew_commands(_TMP_TAG_RE.sub("", text))
    if eid == "godot":
        return _strip_godot_tags(text)
    return text


def _clean_unquoted_sentences(text: str) -> str:
    if text.startswith(("「", "『")) or '"' in text:
        return text
    runs = [
        (sentence, sum(1 for _ in copies))
        for sentence, copies in groupby(part.strip() for part in _SENTENCE_BREAK_RE.split(text) if part.strip())
    ]
    if not any(count > 1 for _, count in runs):
        return text
    japanese_end = max((i + 1 for i, (sentence, _) in enumerate(runs) if _KANA_RE.search(sentence)), default=0)
    variants = runs[japanese_end:]
    if (
        japanese_end
        and variants
        and any(count > 1 for _, count in runs[:japanese_end])
        and all(count > 1 for _, count in variants)
        and _SIMPLIFIED_CHINESE_RE.search(variants[0][0])
    ):
        runs = runs[:japanese_end]
    return "".join(sentence for sentence, _ in runs)


def _collapse_uniform_char_stutter(text: str) -> str:
    if len(text) < 6:
        return text
    runs: list[tuple[str, int]] = [(ch, sum(1 for _ in grp)) for ch, grp in groupby(text)]
    non_nl_runs = [(ch, cnt) for ch, cnt in runs if ch not in ("\r", "\n")]
    if len(non_nl_runs) < 2:
        return text
    letter_runs = [(ch, cnt) for ch, cnt in non_nl_runs if ch.isalnum()]
    if len(letter_runs) < 2 or not all(cnt >= 2 for _, cnt in letter_runs):
        return text
    non_space_runs = [(ch, cnt) for ch, cnt in non_nl_runs if not ch.isspace()]
    single_punct = sum(1 for _, cnt in non_space_runs if cnt == 1)
    if single_punct > 1 or (single_punct == 1 and len(letter_runs) < 5):
        return text

    chosen_k = 0
    for k in (4, 3, 2):
        divisible_letters = sum(1 for _, cnt in letter_runs if cnt % k == 0)
        if k >= 3:
            if len(letter_runs) >= 3 and divisible_letters * 4 >= len(letter_runs) * 3:
                chosen_k = k
                break
            if len(letter_runs) == 2 and divisible_letters == 2 and all(cnt >= k for _, cnt in letter_runs):
                if len(non_space_runs) >= 3 or all(_KANJI_RE.fullmatch(ch) for ch, _ in letter_runs):
                    chosen_k = k
                    break
        else:
            if len(letter_runs) >= 5 and divisible_letters * 5 >= len(letter_runs) * 4:
                chosen_k = 2
                break

    if chosen_k < 2:
        return text

    out: list[str] = []
    for ch, cnt in runs:
        if ch in ("\r", "\n"):
            out.append(ch * cnt)
        else:
            out.append(ch * max(1, (cnt + chosen_k // 2) // chosen_k))
    return "".join(out)


def deduplicate_repeated_text(text: str) -> str:
    if not text:
        return ""
    destuttered = _collapse_uniform_char_stutter(text)
    original = destuttered.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not original:
        return ""
    flattened = _LINE_BREAK_RE.sub("", destuttered).strip()
    candidate = flattened

    def _valid_period(s: str, period: int) -> bool:
        if not (2 <= period < len(s)):
            return False
        if period == 2 and all(_KANA_RE.fullmatch(ch) for ch in s[:2]):
            return False
        return True

    prefix, quote, variants = candidate.partition('"')
    prefix_clean = prefix.strip()
    if quote and variants.endswith('"') and _JAPANESE_RE.search(prefix_clean):
        repeat = (prefix_clean + prefix_clean).find(prefix_clean, 1)
        if _valid_period(prefix_clean, repeat):
            candidate = prefix_clean[:repeat]
    else:
        repeat = (candidate + candidate).find(candidate, 1)
        if _valid_period(candidate, repeat):
            candidate = candidate[:repeat]

    candidate = _REPEATED_QUOTE_RE.sub(r"\1", candidate)
    candidate = _clean_unquoted_sentences(candidate)
    return original if candidate == flattened else candidate


def split_speaker_and_dialogue(speaker: str, text: str) -> tuple[str, str]:
    clean_speaker = speaker.strip()
    clean_text = text.strip()
    if clean_speaker:
        return clean_speaker, clean_text
    match = _BRACKETED_SPEAKER_RE.match(clean_text)
    if match is not None:
        extracted_speaker = match.group(1).strip()
        remaining_dialogue = match.group(2).strip()
        if extracted_speaker and remaining_dialogue:
            return extracted_speaker, remaining_dialogue
    return "", clean_text


def _strip_lucasystem_tags(text: str) -> str:
    out = _LUCASYSTEM_RUBY_RE.sub(r"\1", text)
    out = _LUCASYSTEM_GROUP_RE.sub(r"\1", out)
    out = _LUCASYSTEM_BRACKET_TAG_RE.sub("", out)
    out = _LUCASYSTEM_NL_RE.sub("\n", out)
    out = _LUCASYSTEM_CTRL_TAG_RE.sub("", out)
    out = _LUCASYSTEM_PCT_CTRL_RE.sub("", out)
    out = out.translate(_LUCASYSTEM_PUNCT_TRANS)
    return _LUCASYSTEM_CTRL_CHARS_RE.sub("", out)


def _split_lucasystem_speaker_and_dialogue(speaker: str, text: str) -> tuple[str, str]:
    clean_speaker = speaker.strip()
    clean_text = text.strip()
    if clean_speaker:
        if clean_speaker.startswith("@"):
            clean_speaker = clean_speaker[1:].strip()
        if clean_speaker.startswith("【") and clean_speaker.endswith("】") and len(clean_speaker) > 2:
            clean_speaker = clean_speaker[1:-1].strip()
        return clean_speaker, clean_text

    match = _LUCASYSTEM_SPEAKER_PREFIX_RE.match(clean_text)
    if match is not None:
        extracted = match.group(1).strip()
        remaining = match.group(2).strip()
        if extracted and remaining:
            return extracted, remaining
    return "", clean_text


def _is_ascii_programmatic_identifier(s: str) -> bool:
    if not s.isascii() or not _ASCII_IDENT_TOKEN_RE.fullmatch(s):
        return False
    if "_" in s or any(ch.isdigit() for ch in s):
        return True
    if _LOWER_CAMEL_OR_HUNGARIAN_RE.fullmatch(s):
        return True
    if _PASCAL_IDENT_RE.fullmatch(s):
        return True
    return False


def is_technical_noise(text: str) -> bool:
    s = text.strip()
    if not s:
        return True
    if not any(ch.isalnum() for ch in s):
        return True
    if _ASCII_PUNCT_OR_DIGITS_RE.fullmatch(s):
        return True
    if _HEX_ADDR_RE.fullmatch(s):
        return True
    if _FPS_TELEMETRY_RE.fullmatch(s):
        return True
    if _WINDOWS_PATH_RE.fullmatch(s):
        return True
    if _ASSET_OR_SCRIPT_FILE_RE.fullmatch(s):
        return True
    if _POSIX_ASSET_PATH_RE.fullmatch(s):
        return True
    if _is_ascii_programmatic_identifier(s):
        return True
    return False


def score_dialogue_priority(text: str, *, is_vm_primary: bool = False) -> int:
    if is_vm_primary:
        return 100
    s = text.strip()
    if not s or is_technical_noise(s):
        return 0

    if s in _UI_UPPER_TOKENS or (s.isascii() and s.isupper() and len(s) <= 16):
        return 5

    score = 15

    if any(open_q in s and close_q in s for open_q, close_q in _DIALOGUE_QUOTE_PAIRS):
        score += 22
    elif any(ch in _DIALOGUE_QUOTE_CHARS for ch in s):
        score += 16
    elif s.count('"') >= 2:
        score += 6

    if _KANA_RE.search(s):
        score += 24
    elif _KANJI_RE.search(s):
        score += 16
    else:
        words = _LATIN_WORD_RE.findall(s)
        if len(words) >= 4:
            score += 20
        elif len(words) >= 2:
            score += 12

    if any(ch in _SENTENCE_PUNCT_CHARS for ch in s):
        score += 15

    length = len(s)
    if 8 <= length <= 160:
        score += 18
    elif 4 <= length <= 200:
        score += 14
    elif 2 <= length < 4:
        score += 4
    elif 200 < length <= 500:
        score += 8
    elif length > 500:
        score -= 10

    if s.casefold() in _UI_LOWER_TOKENS:
        score -= 20

    return max(0, min(89, score))


def clean_hook_event(payload: Mapping[str, Any], *, engine_id: str) -> CleanedHookEvent | None:
    if not isinstance(payload, Mapping):
        return None
    raw_stream = payload.get("stream")
    if not isinstance(raw_stream, str):
        return None
    stream = raw_stream.strip()
    if not stream:
        return None

    encoding = str(payload.get("encoding") or "auto")
    raw_text_field = payload.get("text")
    if isinstance(raw_text_field, str) and (raw_text_field or not payload.get("rawHex")):
        raw_text = _sanitize_decoded(raw_text_field)
    else:
        raw_hex = payload.get("rawHex")
        if not isinstance(raw_hex, str) or not raw_hex.strip():
            return None
        try:
            raw_bytes = bytes.fromhex(raw_hex)
        except ValueError:
            return None
        raw_text = decode_payload(raw_bytes, encoding)

    stripped_text = strip_engine_tags(raw_text, engine_id)
    deduped_text = deduplicate_repeated_text(stripped_text)

    raw_speaker = str(payload.get("speaker") or "")
    if not raw_speaker.strip():
        raw_speaker_hex = payload.get("speakerHex")
        if isinstance(raw_speaker_hex, str) and raw_speaker_hex.strip():
            try:
                raw_speaker = decode_payload(bytes.fromhex(raw_speaker_hex), encoding)
            except ValueError:
                raw_speaker = ""
    cleaned_speaker_input = strip_engine_tags(_sanitize_decoded(raw_speaker), engine_id)
    norm_eid = (engine_id or "").strip().lower()
    if norm_eid == "yuris":
        speaker, cleaned_text = _split_yuris_speaker_and_dialogue(
            cleaned_speaker_input, deduped_text
        )
    elif norm_eid == "qlie":
        raw_sp, cleaned_text = split_speaker_and_dialogue(cleaned_speaker_input, deduped_text)
        speaker = _normalize_qlie_display_speaker(raw_sp)
    elif norm_eid == "majiro":
        speaker, cleaned_text = _split_majiro_speaker_and_dialogue(
            cleaned_speaker_input, deduped_text
        )
    elif norm_eid == "lucasystem":
        speaker, cleaned_text = _split_lucasystem_speaker_and_dialogue(
            cleaned_speaker_input, deduped_text
        )
    elif norm_eid == "nexas":
        pre_speaker = _normalize_nexas_speaker(_sanitize_decoded(raw_speaker))
        speaker, cleaned_text = split_speaker_and_dialogue(pre_speaker, deduped_text)
        speaker = _normalize_nexas_speaker(speaker)
    elif norm_eid == "cmvs":
        pre_speaker = _normalize_cmvs_speaker(_sanitize_decoded(raw_speaker))
        speaker, cleaned_text = split_speaker_and_dialogue(pre_speaker, deduped_text)
        speaker = _normalize_cmvs_speaker(speaker)
    elif norm_eid == "systemnnn":
        pre_speaker = _normalize_systemnnn_speaker(_sanitize_decoded(raw_speaker))
        speaker, cleaned_text = split_speaker_and_dialogue(pre_speaker, deduped_text)
        speaker = _normalize_systemnnn_speaker(speaker)
    else:
        speaker, cleaned_text = split_speaker_and_dialogue(cleaned_speaker_input, deduped_text)

    if is_technical_noise(cleaned_text):
        return None

    raw_auto = (
        payload.get("auto_select")
        if "auto_select" in payload
        else payload.get("autoSelect", False)
    )
    auto_select = bool(raw_auto)
    raw_priority = payload.get("priority")
    if isinstance(raw_priority, int) and not isinstance(raw_priority, bool) and raw_priority > 0:
        priority = int(raw_priority)
    else:
        priority = score_dialogue_priority(cleaned_text, is_vm_primary=auto_select)

    hook = str(payload.get("hook") or "").strip() or engine_id
    label = str(payload.get("label") or "").strip() or f"{hook} ({stream})"

    return CleanedHookEvent(
        stream=stream,
        hook=hook,
        label=label,
        speaker=speaker,
        text=cleaned_text,
        auto_select=auto_select,
        priority=priority,
    )
