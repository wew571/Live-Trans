"""Unit tests for core.hook.text_cleaner."""

from dataclasses import FrozenInstanceError
import pytest

from core.hook.text_cleaner import (
    CleanedHookEvent,
    clean_hook_event,
    decode_payload,
    deduplicate_repeated_text,
    is_technical_noise,
    score_dialogue_priority,
    split_speaker_and_dialogue,
    strip_engine_tags,
)


def test_decode_payload_handles_utf16le_cp932_utf8_and_auto_fallback():
    jp_text = "「おはようございます、夏生さん！」"

    # Explicit UTF-16LE and UTF-16 (with BOM, NUL padding, and lone surrogate cleanup)
    utf16le_bytes = jp_text.encode("utf-16-le") + b"\x00\x00\x00\xd8"
    assert decode_payload(utf16le_bytes, "utf-16-le") == jp_text
    assert decode_payload(jp_text.encode("utf-16"), "utf-16") == jp_text

    # Explicit CP932 / Shift_JIS
    cp932_bytes = jp_text.encode("cp932") + b"\x00"
    assert decode_payload(cp932_bytes, "cp932") == jp_text
    assert decode_payload(cp932_bytes, "shift_jis") == jp_text

    # Explicit UTF-8
    utf8_bytes = jp_text.encode("utf-8") + b"\x00"
    assert decode_payload(utf8_bytes, "utf-8") == jp_text

    # Auto mode: strict UTF-8
    assert decode_payload(jp_text.encode("utf-8"), "auto") == jp_text

    # Auto mode: strict CP932 when bytes are invalid UTF-8 (including NEC/IBM extended chars)
    assert decode_payload(jp_text.encode("cp932"), "auto") == jp_text
    cp932_ext = "①㈱髙﨑「こんにちは」"
    assert decode_payload(cp932_ext.encode("cp932"), "auto") == cp932_ext

    # Auto mode: UTF-16LE via BOM, NUL interleaving, and WCHAR NUL terminator (even with 0xFF high bytes)
    assert decode_payload(b"\xff\xfe" + jp_text.encode("utf-16-le"), "auto") == jp_text
    assert decode_payload("「テスト！」\x00".encode("utf-16-le"), "auto") == "「テスト！」"
    mixed_utf16 = "Hello、世界！".encode("utf-16-le")
    assert decode_payload(mixed_utf16, "auto") == "Hello、世界！"
    ascii_utf16 = "Hello World".encode("utf-16-le")
    assert decode_payload(ascii_utf16, "auto") == "Hello World"

    # Auto mode: corrupted bytes (even byte length, no BOM/NUL interleaving) fall back to UTF-8 replace
    corrupted = b"ok\xff\x80"
    decoded_fallback = decode_payload(corrupted, "auto")
    assert decoded_fallback.startswith("ok")
    assert "\ufffd" in decoded_fallback
    assert "\x00" not in decoded_fallback


def test_strip_engine_tags_preserves_escaped_braces_and_dialogue_brackets():
    # Ren'Py tags + escaped {{ -> { + dialogue brackets
    renpy_raw = (
        "{color=#ff88aa}{b}アトリ{/b}{/color}：「{size=+4}高性能{/size}ですから！"
        "{w=0.5}{nw}{cps=25}{i}本当{/i}{/cps}{fast}{plain}」 {{秘密} {{秘密}} [player] (笑)"
    )
    assert (
        strip_engine_tags(renpy_raw, "renpy")
        == "アトリ：「高性能ですから！本当」 {秘密} {秘密}} [player] (笑)"
    )

    # All remaining Ren'Py tags in the specification
    renpy_more = (
        "{font=VL-Gothic.ttf}{u}下線{/u}{s}取消{/s}{/font}"
        "{a=jump:next}リンク{/a}{space=12}{vspace=4}{image=heart.png}{nw=1}{w}{p=1.0}"
    )
    assert strip_engine_tags(renpy_more, "renpy") == "下線取消リンク"

    # Escaped Ren'Py tag {{color=...} must become literal {color=...}, not be stripped
    assert strip_engine_tags("{{color=#fff}not a tag", "renpy") == "{color=#fff}not a tag"

    # Auto mode strips Ren'Py tags when a real Ren'Py tag matches, leaving plain braces alone otherwise
    assert strip_engine_tags("{alpha=0.8}{outlinecolor=#000}『テスト』{/outlinecolor}{/alpha}{p}", "auto") == "『テスト』"
    assert strip_engine_tags("No tags {{here}}", "auto") == "No tags {{here}}"

    # KiriKiri / KAG inline tags: [r] -> \n, [ruby text=...] keeps base kanji, wait/page/font stripped
    kirikiri_raw = (
        "[font size=26 color=0xffffff]「[ruby text=\"わたし\"]私[ruby text=たち]達の"
        "[ruby text='ひみつ']秘密だよ」[l][r]『[player]さん(笑)』[wait time=300][resetfont][p][cm][er][np]"
    )
    assert strip_engine_tags(kirikiri_raw, "kirikiri") == "「私達の秘密だよ」\n『[player]さん(笑)』"

    # RGSS message control codes (case-insensitive \c / \C, \i, \s, waits, gold, instant)
    rgss_raw = r"\>\C[2]「気をつけて、[player]！」\c[0]\.\|\!\I[16]\s[3]\<\$ (笑)\^"
    assert strip_engine_tags(rgss_raw, "rgss") == "「気をつけて、[player]！」 (笑)"

    # WebView (RPG Maker MV/MZ $gameMessage.allText() + inline TMP/HTML style tags)
    assert strip_engine_tags(r"\C[2]「おはよう！」\C[0]", "webview") == "「おはよう！」"
    assert (
        strip_engine_tags(r"<color=#ff88aa>\>\C[2]「おはよう！」\c[0]\.\!</color>", "webview")
        == "「おはよう！」"
    )
    webview_rmmv_ev = clean_hook_event(
        {
            "stream": "webview:rmmv_message",
            "hook": "RMMV",
            "speaker": "アトリ",
            "text": r"\C[2]「おはよう！」\C[0]",
            "auto_select": True,
            "priority": 98,
        },
        engine_id="webview",
    )
    assert webview_rmmv_ev is not None
    assert webview_rmmv_ev.speaker == "アトリ"
    assert webview_rmmv_ev.text == "「おはよう！」"


def test_deduplicate_repeated_text_cleans_kirikiriz_multilingual_batches():
    # 1. Consecutive repeated Japanese quotes (both 「...」 and 『...』), preserving intentional later repeat
    first = "「ねえ、ねえ！」"
    second = "「どうしたの？」"
    assert deduplicate_repeated_text(first * 3 + second * 2 + first) == first + second + first
    assert deduplicate_repeated_text("『本当？』" * 4) == "『本当？』"

    # 2. Prefix k-fold Japanese repeat followed by quoted language variants
    jp_line = "静かな海だった。"
    batch_with_quoted_variants = jp_line * 4 + '"这是宁静的大海。"' * 2
    assert deduplicate_repeated_text(batch_with_quoted_variants) == jp_line

    # 3. Entire flattened string is an exact k-fold self-concatenation (including wrapped + unwrapped copies)
    part_a = "「……誰かに借りて読んでたのか。"
    part_b = "いつの間に」"
    complete = part_a + part_b
    for wrap in ("\n", "\\\n", r"\n", "\r\n", r"\r\n"):
        wrapped = part_a + wrap + part_b
        assert deduplicate_repeated_text(wrapped * 2 + complete * 4 + wrap) == complete

    # Preserves line breaks in unrepeated dialogue
    unrepeated = "「一緒に行こう。」\n「うん。」"
    assert deduplicate_repeated_text(unrepeated) == unrepeated

    # 4. Unquoted consecutive repeated sentences & trailing Simplified/Traditional Chinese variants
    japanese = "無邪気でいられた時代は、もう戻りはしない。"
    simplified = "天真无邪的童年时代，一去不复返。"
    traditional = "天真無邪的童年時代，一去不復返。"
    assert deduplicate_repeated_text(japanese * 4 + simplified * 2 + traditional * 2) == japanese

    # Preserves distinct kanji-only Japanese continuation sentence after repeated Kana sentence
    assert deduplicate_repeated_text("もう行く。" * 3 + "了解。" * 2) == "もう行く。了解。"


def test_deduplicate_repeated_text_collapses_multipass_character_stutter_while_preserving_natural_repeats():
    # Exact 3x per-character tripling from ATRI Kirikiri GDI GetGlyphOutlineW (both 3x and 2x trailing '。')
    atri_raw_3x = "".join(ch * 3 for ch in "最初はその予定だったらしい。")
    atri_raw_partial_dot = "".join(ch * 3 for ch in "最初はその予定だったらしい") + "。。"
    assert deduplicate_repeated_text(atri_raw_3x) == "最初はその予定だったらしい。"
    assert deduplicate_repeated_text(atri_raw_partial_dot) == "最初はその予定だったらしい。"

    # Preserves genuine double characters ("いい", "ここ") inside a 3x multi-pass burst
    doubled_in_3x = "".join(ch * 3 for ch in "いいえ、ここは大丈夫。")
    assert deduplicate_repeated_text(doubled_in_3x) == "いいえ、ここは大丈夫。"

    # 2x shadow+fill multi-pass burst on English with legitimate double 'll'
    en_2x = "".join(ch * 2 for ch in "Hello world!")
    assert deduplicate_repeated_text(en_2x) == "Hello world!"

    # Short 2-char / quoted / bracketed-speaker 3x Kirikiri bursts
    assert deduplicate_repeated_text("はははいいい。。。") == "はい。"
    assert deduplicate_repeated_text("アアアトトトリリリ") == "アトリ"
    assert deduplicate_repeated_text("夏夏夏生生生") == "夏生"

    stuttered_event = clean_hook_event(
        {
            "stream": "krkr:glyph|ATRI-MyDearMoments-.exe+0x168638",
            "hook": "Kirikiri",
            "text": "【【【夏夏夏生生生】】】「「「はははいいい。。。」」」",
        },
        engine_id="kirikiri",
    )
    assert stuttered_event is not None
    assert stuttered_event.speaker == "夏生"
    assert stuttered_event.text == "「はい。」"

    # Must NEVER corrupt natural expressive Japanese or normal double characters
    natural_samples = (
        "いいえ、ちがいます。",
        "えええ？？？",
        "ああ！！",
        "うう……",
        "・・・",
        "……",
        "ははは",
        "ハハハ！！！",
        "わあああ！",
        "「えええ？？？」",
    )
    for sample in natural_samples:
        assert deduplicate_repeated_text(sample) == sample, f"Corrupted natural text: {sample!r}"


def test_split_speaker_and_dialogue_extracts_bracketed_speaker_when_vm_speaker_absent():
    # Existing VM speaker takes precedence and trims whitespace
    assert split_speaker_and_dialogue("  アトリ  ", "  「高性能ですから！」  ") == (
        "アトリ",
        "「高性能ですから！」",
    )
    assert split_speaker_and_dialogue("夏生", "【別名】「そのまま残す」") == (
        "夏生",
        "【別名】「そのまま残す」",
    )

    # Bracketed speaker extracted when VM speaker is empty
    assert split_speaker_and_dialogue("", "【アトリ】「高性能ですから！」") == (
        "アトリ",
        "「高性能ですから！」",
    )
    assert split_speaker_and_dialogue("   ", "【夏生】\n『……そうだな』") == (
        "夏生",
        "『……そうだな』",
    )
    assert split_speaker_and_dialogue("", "【ナレーション】 静かな朝だった。") == (
        "ナレーション",
        "静かな朝だった。",
    )

    # Rejects empty dialogue after bracket, >24 chars speaker, or sentence punctuation inside brackets
    assert split_speaker_and_dialogue("", "【アトリ】") == ("", "【アトリ】")
    long_name = "あ" * 25
    assert split_speaker_and_dialogue("", f"【{long_name}】「長すぎる」") == (
        "",
        f"【{long_name}】「長すぎる」",
    )
    for invalid_bracket in ("【大変だ！】「逃げろ！」", "【なぜ？】「待って」", "【注意。】テスト", "【改\n行】「だめ」"):
        assert split_speaker_and_dialogue("", invalid_bracket) == ("", invalid_bracket)


def test_noise_filter_and_priority_scoring_rank_dialogue_above_ui_labels():
    noise_samples = [
        "",
        "   \t\r\n  ",
        "……",
        "---",
        "12345",
        "0x7ff61234",
        "bg_01.png",
        "voice_01.ogg",
        "data.xp3",
        "root.pfs",
        "scene01.ast",
        r"C:\Games\ATRI\ATRI-MyDearMoments-.exe",
        r"C:\Games\...",
        "system/config.ks",
        "Graphics/Pictures/bg_01",
        "/usr/local/share/game",
        "60 FPS",
        "59.94fps",
        "00:14:22",
        "m_pTextureDiffuse01",
        "g_renderTarget",
        "UI_Btn_Start",
        "tex01_bg",
        "pTextureDiffuse",
        "dwFlags",
        "renderTarget",
        "TextureDiffuse01",
        "RenderTarget",
    ]
    for sample in noise_samples:
        assert is_technical_noise(sample) is True, f"Expected technical noise: {sample!r}"

    non_noise_samples = [
        "SAVE",
        "START",
        "Hello!",
        "Yes",
        "Stop",
        "Wait...",
        "ありがとう。",
        "「おはようございます！」",
        "Where are we going?",
    ]
    for sample in non_noise_samples:
        assert is_technical_noise(sample) is False, f"Expected non-noise: {sample!r}"

    # VM primary always returns 100
    assert score_dialogue_priority("SAVE", is_vm_primary=True) == 100
    assert score_dialogue_priority("「おはよう！」", is_vm_primary=True) == 100

    # Non-VM scores lie in 0..89 and rank natural dialogue well above short all-caps UI labels
    quoted_jp = score_dialogue_priority("「おはようございます、夏生さん！」")
    plain_jp = score_dialogue_priority("静かな海だった。")
    prose_en = score_dialogue_priority("I didn't think we would meet again here.")
    assert 0 <= quoted_jp <= 89
    assert 0 <= plain_jp <= 89
    assert 0 <= prose_en <= 89

    ui_tokens = ("SAVE", "LOAD", "AUTO", "SKIP", "CONFIG", "TITLE", "LOG", "BACK", "START", "EXIT")
    for token in ui_tokens:
        ui_score = score_dialogue_priority(token)
        assert 0 <= ui_score <= 89
        assert ui_score < plain_jp
        assert ui_score < prose_en
        assert ui_score < quoted_jp
    assert quoted_jp > plain_jp


def test_clean_hook_event_end_to_end_from_raw_hex_and_text_payloads():
    # 1. Text payload (VM hook with auto_select=True, Ren'Py tags)
    vm_event = clean_hook_event(
        {
            "stream": "renpy:say",
            "hook": "RenPySay",
            "label": "Ren'Py Dialogue",
            "speaker": "  アトリ  ",
            "text": "{color=#ff88aa}「高性能ですから！」{/color}{w=0.3}",
            "auto_select": True,
        },
        engine_id="renpy",
    )
    assert vm_event == CleanedHookEvent(
        stream="renpy:say",
        hook="RenPySay",
        label="Ren'Py Dialogue",
        speaker="アトリ",
        text="「高性能ですから！」",
        auto_select=True,
        priority=100,
    )
    with pytest.raises(FrozenInstanceError):
        vm_event.text = "mutated"  # type: ignore[misc]

    # 2. rawHex payload (CP932 encoded KiriKiri text with inline tags, repeat batch, bracketed speaker)
    raw_kag = "【夏生】[r]「おはよう！」[l]「おはよう！」[p]"
    hex_event = clean_hook_event(
        {
            "stream": "win32:TextOutA",
            "rawHex": raw_kag.encode("cp932").hex(),
            "encoding": "auto",
        },
        engine_id="kirikiri",
    )
    assert hex_event is not None
    assert hex_event.stream == "win32:TextOutA"
    assert hex_event.hook == "kirikiri"
    assert hex_event.label == "kirikiri (win32:TextOutA)"
    assert hex_event.speaker == "夏生"
    assert hex_event.text == "「おはよう！」"
    assert hex_event.auto_select is False
    assert 50 <= hex_event.priority <= 89

    # Explicit positive int priority override is honored, while bool priority=True is not treated as 1
    override_event = clean_hook_event(
        {"stream": "rgss:draw", "text": r"\C[2]勇者の剣を手に入れた！\!", "priority": 77},
        engine_id="rgss",
    )
    assert override_event is not None
    assert override_event.text == "勇者の剣を手に入れた！"
    assert override_event.priority == 77

    bool_priority_event = clean_hook_event(
        {"stream": "rgss:draw", "text": "「本当に？」", "priority": True},
        engine_id="rgss",
    )
    assert bool_priority_event is not None
    assert bool_priority_event.priority > 50

    # Technical noise, missing/empty stream, or malformed payload returns None
    assert clean_hook_event({"stream": "s1", "text": "bg_01.png"}, engine_id="kirikiri") is None
    assert clean_hook_event({"stream": "", "text": "こんにちは。"}, engine_id="renpy") is None
    assert clean_hook_event({"text": "こんにちは。"}, engine_id="renpy") is None
    assert clean_hook_event({"stream": "s1", "rawHex": "zz-not-hex"}, engine_id="renpy") is None


def test_decode_payload_utf32le_handles_japanese_null_terminator_and_invalid_scalars():
    import struct

    expected = "「おはよう！」"
    raw_with_nul_and_garbage = (
        expected.encode("utf-32-le")
        + b"\x00\x00\x00\x00"
        + "ゴミデータ".encode("utf-32-le")
    )
    for enc in ("utf-32-le", "utf32le", "utf_32_le", "utf-32", "UTF-32LE"):
        assert decode_payload(raw_with_nul_and_garbage, enc) == expected

    # Does not truncate on 0x00 high bytes of ASCII / BMP characters, and skips leading UTF-32LE BOM
    mixed = "Hello、世界！😊"
    bom_prefixed = b"\xff\xfe\x00\x00" + mixed.encode("utf-32-le")
    assert decode_payload(bom_prefixed, "utf-32-le") == mixed
    assert decode_payload(mixed.encode("utf-32"), "utf-32") == mixed

    # Ignores trailing < 4 partial bytes
    assert decode_payload(expected.encode("utf-32-le") + b"\x42\x30\x00", "utf-32-le") == expected
    assert decode_payload(b"\x41\x00\x00", "utf-32-le") == ""

    # Cleanly filters out UTF-16 surrogates (0xD800..0xDFFF) and out-of-range scalars (> 0x10FFFF)
    with_invalid_scalars = (
        "あ".encode("utf-32-le")
        + struct.pack("<IIII", 0xD800, 0xDFFF, 0x110000, 0xFFFFFFFF)
        + "い".encode("utf-32-le")
        + b"\x00\x00\x00\x00"
        + "う".encode("utf-32-le")
    )
    assert decode_payload(with_invalid_scalars, "utf-32-le") == "あい"


def test_strip_engine_tags_cleans_unity_tmp_tags_without_eating_emoticons_or_comparisons():
    sample = "<color=#ff00aa><b>アトリ</b></color>: <size=120%>おはよう！</size><sprite=3><page>"
    for engine in ("unity", "dotnet", "webview", "unreal"):
        assert strip_engine_tags(sample, engine) == "アトリ: おはよう！"

    rich_tmp = (
        "<#ff88aa><i><u><s><sup>1</sup><sub>2</sub></s></u></i></color>"
        "<nobr><allcaps>A</allcaps><smallcaps>b</smallcaps><lowercase>C</lowercase><uppercase>d</uppercase></nobr>"
        "<strikethrough>X</strikethrough><alpha=#88><mark=#ffff00aa>Hi</mark>"
        "<cspace=0.2em><mspace=1em><line-height=120%><line-indent=10%><margin=4><pos=50%>"
        "<space=8><voffset=2><width=80%><indent=10%><align=\"center\">Center</align>"
        "<font=\"Noto\" material=\"Out\"><font-weight=700>Bold</font-weight></font>"
        "<sprite name=\"coin\" tint=1/><link=\"id1\">Link</link>"
        "<gradient=\"Gold\">SSR</gradient><rotate=15>!</rotate><scale=1.2>?</scale>"
    )
    assert strip_engine_tags(rich_tmp, "unity") == "12AbCdXHiCenterBoldLinkSSR!?"

    # Preserves emoticons, math inequalities, and unknown angle-bracket tokens
    assert strip_engine_tags("I <3 you", "unity") == "I <3 you"
    assert strip_engine_tags("HP < 50", "unity") == "HP < 50"
    assert strip_engine_tags("a < b > c", "unity") == "a < b > c"
    assert strip_engine_tags("if n<i and i>=0", "webview") == "if n<i and i>=0"
    assert strip_engine_tags("Hello <Player>!", "unreal") == "Hello <Player>!"


def test_strip_engine_tags_cleans_godot_bbcode_and_preserves_escaped_brackets():
    raw = "[wave amp=50 freq=2][color=yellow]Hello[/color][/wave] [lb]World[rb][img]res://icon.png[/img]"
    assert strip_engine_tags(raw, "godot") == "Hello [World]"

    # Escaped [lb]color=red[rb] must render as literal [color=red], not get stripped as BBCode
    escaped_bbcode = "[lb]color=red[rb]Literal[lb]/color[rb]"
    assert strip_engine_tags(escaped_bbcode, "godot") == "[color=red]Literal[/color]"

    # Extended RichTextLabel BBCode tags & multiple [img] spans, preserving non-BBCode dialogue brackets
    extended = (
        "[img=32x32]res://a.png[/img]【アトリ】[b][i][u][s][code][center][left][right][fill][indent]"
        "[ul][ol][p][font_size=24][outline_size=2][outline_color=black][bgcolor=#000][fgcolor=#fff]"
        "[font=res://f.ttf][url=https://example.com][hint=tip][tornado radius=5][shake rate=20 level=10]"
        "[fade start=4 length=14][rainbow freq=0.2][pulse freq=1.0][table=2][cell][dropcap font_size=48]"
        "[opentype_features=calt=0][Quest] [S Rank] 完了！[br]"
        "[/opentype_features][/dropcap][/cell][/table][/pulse][/rainbow][/fade][/shake][/tornado]"
        "[/hint][/url][/font][/fgcolor][/bgcolor][/outline_color][/outline_size][/font_size]"
        "[/p][/ol][/ul][/indent][/fill][/right][/left][/center][/code][/s][/u][/i][/b]"
        "[img width=16]res://b.png[/img]"
    )
    assert strip_engine_tags(extended, "godot") == "【アトリ】[Quest] [S Rank] 完了！"


def test_strip_engine_tags_cleans_stardew_portrait_suffixes():
    assert strip_engine_tags("Good morning, farmer!$h", "dotnet") == "Good morning, farmer!"
    assert strip_engine_tags("Ugh... leave me alone.$a", "dotnet") == "Ugh... leave me alone."
    assert (
        strip_engine_tags("Hi there!$h#$b#Welcome to Pelican Town!$u", "dotnet")
        == "Hi there! Welcome to Pelican Town!"
    )
    assert strip_engine_tags("Wait a second.$s $b Really?$k", "dotnet") == "Wait a second. Really?"
    assert strip_engine_tags("Question?$q#Answer!$r^Next line.$l$e", "dotnet") == "Question?#Answer!^Next line."
    assert strip_engine_tags("Hello!$b$b", "dotnet") == "Hello!"
    assert strip_engine_tags("Hello!#$b##$b#World!", "dotnet") == "Hello! World!"
    assert strip_engine_tags("Check $home and $user.", "dotnet") == "Check $home and $user."

    # Must NEVER strip real dollar currency amounts
    assert strip_engine_tags("It costs $500.", "dotnet") == "It costs $500."
    assert strip_engine_tags("That'll be $1,000, please!", "dotnet") == "That'll be $1,000, please!"
    assert strip_engine_tags("Only $9.99 today!", "dotnet") == "Only $9.99 today!"


def test_clean_hook_event_supports_v2_modern_engines_and_utf32le_raw_hex():
    # Godot 4 UTF-32LE rawHex with BBCode + bracketed speaker + trailing NUL garbage
    godot_raw = (
        "[color=cyan]【アトリ】[/color][wave amp=25]「高性能ですから！」[/wave]".encode("utf-32-le")
        + b"\x00\x00\x00\x00"
        + "NOISE".encode("utf-32-le")
    )
    godot_ev = clean_hook_event(
        {
            "stream": "godot:rich_text|Game.exe+0x1200",
            "hook": "RichTextLabel::set_text",
            "rawHex": godot_raw.hex(),
            "encoding": "utf-32-le",
            "auto_select": False,
        },
        engine_id="godot",
    )
    assert godot_ev is not None
    assert godot_ev.speaker == "アトリ"
    assert godot_ev.text == "「高性能ですから！」"
    assert godot_ev.auto_select is False
    assert 50 <= godot_ev.priority <= 89

    # Unity TMP tags in both speaker and dialogue
    unity_ev = clean_hook_event(
        {
            "stream": "unity:tmp_text|GameAssembly.dll+0x4500",
            "hook": "TMP_Text::set_text",
            "speaker": "<color=#ff88aa><b>夏生</b></color>",
            "text": "<size=110%>「おはようございます！」</size><page>",
            "auto_select": False,
        },
        engine_id="unity",
    )
    assert unity_ev is not None
    assert unity_ev.speaker == "夏生"
    assert unity_ev.text == "「おはようございます！」"
    assert unity_ev.auto_select is False
    assert 50 <= unity_ev.priority <= 89

    # .NET / Stardew primary dialogue hook with explicit priority=98
    dotnet_ev = clean_hook_event(
        {
            "stream": "dotnet:DialogueBox",
            "hook": "DialogueBox",
            "text": "Good morning, farmer!$h#$b#It costs $500.$u",
            "auto_select": True,
            "priority": 98,
        },
        engine_id="dotnet",
    )
    assert dotnet_ev is not None
    assert dotnet_ev.text == "Good morning, farmer! It costs $500."
    assert dotnet_ev.auto_select is True
    assert dotnet_ev.priority == 98

    # Auto-discovered native hook on unknown_native with priority=94
    auto_ev = clean_hook_event(
        {
            "stream": "auto:Game.exe+0x88100|rcx|utf-32-le",
            "hook": "AutoHook",
            "rawHex": ("「見つけた！」".encode("utf-32-le") + b"\x00\x00\x00\x00").hex(),
            "encoding": "utf-32-le",
            "auto_select": True,
            "priority": 94,
        },
        engine_id="unknown_native",
    )
    assert auto_ev is not None
    assert auto_ev.text == "「見つけた！」"
    assert auto_ev.auto_select is True
    assert auto_ev.priority == 94
