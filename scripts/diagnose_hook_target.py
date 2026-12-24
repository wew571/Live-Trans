"""Offline read-only diagnostic inspector for Windows game executables and Text Hook targets.

Usage:
    py -3.12 scripts/diagnose_hook_target.py <path-to-game.exe> [--json]

Reads only files on disk (zero process attach, zero writes, zero network). Reports:
- Passive engine classification (`core.hook.detector.detect_engine`)
- Passive anti-cheat file scan (`core.hook.safety.scan_anti_cheat_files`)
- PE architecture (x86 / x64), PE fingerprint, imports, and text/font-relevant exports
- 16-byte header magics for archive/script files in the game directory and immediate subfolders
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import struct
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.hook.auto_hook_store import compute_pe_fingerprint
from core.hook.detector import (
    detect_engine,
    has_pe_cli_header,
    has_win32_text_or_dynamic_imports,
)
from core.hook.safety import scan_anti_cheat_files

_ARCHIVE_EXTS = frozenset(
    {
        ".arc",
        ".pac",
        ".pak",
        ".pck",
        ".pack",
        ".int",
        ".ypf",
        ".cpz",
        ".xp3",
        ".pfs",
        ".nsa",
        ".sar",
        ".dat",
        ".rpa",
        ".rgssad",
        ".rgss2a",
        ".rgss3a",
        ".rld",
        ".mjo",
        ".ws2",
        ".cst",
        ".hg3",
        ".ps2",
        ".ps3",
        ".src",
    }
)

_EXPORT_KEYWORDS = (
    "ft_load",
    "ft_get_char",
    "ft_render",
    "ttf_render",
    "ttf_open",
    "lua_",
    "lual_",
    "tvp",
    "rgss",
    "pal",
    "text",
    "glyph",
    "draw",
    "string",
    "say",
    "msg",
    "dialogue",
    "script",
    "mono_",
    "il2cpp_",
)


def _rva_to_offset(sections: list[tuple[int, int, int, int]], rva: int) -> int | None:
    if rva <= 0:
        return None
    for vaddr, span, raw_size, raw_ptr in sections:
        if vaddr <= rva < vaddr + span:
            delta = rva - vaddr
            return raw_ptr + delta if delta < raw_size else None
    return None


def inspect_pe_metadata(pe_path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "exists": pe_path.is_file(),
        "size": pe_path.stat().st_size if pe_path.is_file() else 0,
        "arch": "unknown",
        "fingerprint": compute_pe_fingerprint(pe_path),
        "has_cli_header": has_pe_cli_header(pe_path),
        "has_text_or_dynamic_imports": has_win32_text_or_dynamic_imports(pe_path),
        "imports": [],
        "export_count": 0,
        "interesting_exports": [],
    }
    if not pe_path.is_file():
        return info

    try:
        data = pe_path.read_bytes()
    except OSError as exc:
        info["read_error"] = str(exc)
        return info

    if len(data) < 0x40 or data[:2] != b"MZ":
        return info
    (pe_off,) = struct.unpack_from("<I", data, 0x3C)
    if pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\x00\x00":
        return info

    machine, num_sections, _, _, _, opt_size, _ = struct.unpack_from("<HHIIIHH", data, pe_off + 4)
    opt_off = pe_off + 24
    if opt_off + opt_size > len(data) or opt_size < 112:
        return info
    (magic,) = struct.unpack_from("<H", data, opt_off)
    if magic == 0x020B:
        info["arch"] = "x64"
        dd_off = opt_off + 112
        rva_cnt_off = opt_off + 108
    elif magic == 0x010B:
        info["arch"] = "x86"
        dd_off = opt_off + 96
        rva_cnt_off = opt_off + 92
    else:
        info["arch"] = f"machine:{machine:#x}"
        return info

    (num_dirs,) = struct.unpack_from("<I", data, rva_cnt_off)
    exp_rva, _ = struct.unpack_from("<II", data, dd_off) if num_dirs >= 1 else (0, 0)
    imp_rva, _ = struct.unpack_from("<II", data, dd_off + 8) if num_dirs >= 2 else (0, 0)

    sec_off = opt_off + opt_size
    sections: list[tuple[int, int, int, int]] = []
    for idx in range(min(num_sections, 256)):
        entry_off = sec_off + idx * 40
        if entry_off + 40 > len(data):
            break
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, entry_off + 8)
        span = max(vsize, raw_size)
        if span > 0:
            sections.append((vaddr, span, raw_size, raw_ptr))

    if imp_rva:
        desc_off = _rva_to_offset(sections, imp_rva)
        if desc_off is not None:
            imported_dlls: list[str] = []
            for idx in range(512):
                pos = desc_off + idx * 20
                if pos + 20 > len(data):
                    break
                oft_rva, _, _, name_rva, ft_rva = struct.unpack_from("<IIIII", data, pos)
                if oft_rva == 0 and name_rva == 0 and ft_rva == 0:
                    break
                name_off = _rva_to_offset(sections, name_rva)
                if name_off is None:
                    continue
                end = data.find(b"\x00", name_off, min(len(data), name_off + 256))
                if end > name_off:
                    dll_name = data[name_off:end].decode("ascii", errors="ignore")
                    if dll_name and dll_name not in imported_dlls:
                        imported_dlls.append(dll_name)
            info["imports"] = imported_dlls

    if exp_rva:
        exp_off = _rva_to_offset(sections, exp_rva)
        if exp_off is not None and exp_off + 40 <= len(data):
            _, _, _, _, _, _, _, n_names, _, aon_rva, _ = struct.unpack_from("<IIHHIIIIIII", data, exp_off)
            info["export_count"] = int(n_names)
            aon_off = _rva_to_offset(sections, aon_rva)
            if aon_off is not None:
                interesting: list[str] = []
                for idx in range(min(n_names, 4096)):
                    pos = aon_off + idx * 4
                    if pos + 4 > len(data):
                        break
                    (nrva,) = struct.unpack_from("<I", data, pos)
                    no = _rva_to_offset(sections, nrva)
                    if no is None:
                        continue
                    end = data.find(b"\x00", no, min(len(data), no + 256))
                    if end <= no:
                        continue
                    sym = data[no:end].decode("ascii", errors="ignore")
                    low = sym.lower()
                    if any(key in low for key in _EXPORT_KEYWORDS):
                        interesting.append(sym)
                        if len(interesting) >= 60:
                            break
                info["interesting_exports"] = interesting

    return info


def _magic_preview(path: Path) -> tuple[str, str]:
    try:
        with path.open("rb") as fh:
            head = fh.read(16)
    except OSError:
        return "", ""
    hex_str = " ".join(f"{b:02x}" for b in head)
    ascii_str = "".join(chr(b) if 0x20 <= b <= 0x7E else "." for b in head)
    return hex_str, ascii_str


def inspect_game_directory(exe_path: Path) -> dict[str, Any]:
    resolved = exe_path.resolve() if exe_path.exists() else exe_path.absolute()
    game_dir = resolved.parent
    profile = detect_engine(resolved)
    ac_hit = scan_anti_cheat_files(resolved)

    archives: list[dict[str, Any]] = []
    dlls: list[str] = []
    subdirs: list[str] = []

    def _scan_dir(directory: Path, prefix: str = "") -> None:
        try:
            entries = sorted(directory.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for entry in entries:
            rel = f"{prefix}{entry.name}"
            try:
                if entry.is_dir():
                    if not prefix:
                        subdirs.append(entry.name)
                        _scan_dir(entry, prefix=f"{entry.name}/")
                    continue
                if not entry.is_file():
                    continue
            except OSError:
                continue
            low = entry.name.lower()
            if low.endswith(".dll"):
                dlls.append(rel)
            if (
                entry.suffix.lower() in _ARCHIVE_EXTS
                or low.endswith(".pfs.000")
                or low in ("0.txt", "00.txt", "0.utf", "nscript.dat", "seen.txt", "gameexe.dat", "gameexe.ini")
            ):
                if len(archives) < 64:
                    hex_magic, ascii_magic = _magic_preview(entry)
                    archives.append(
                        {
                            "path": rel,
                            "size": entry.stat().st_size,
                            "magic_hex": hex_magic,
                            "magic_ascii": ascii_magic,
                        }
                    )

    if game_dir.is_dir():
        _scan_dir(game_dir)

    return {
        "exe": str(resolved),
        "engine_profile": asdict(profile),
        "anti_cheat_files": ac_hit,
        "pe": inspect_pe_metadata(resolved),
        "subdirs": subdirs[:40],
        "dlls": dlls[:60],
        "archives_and_markers": archives,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect a Windows game .exe for MangaLens Text Hook.")
    parser.add_argument("exe", type=Path, help="Path to target game executable")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    args = parser.parse_args(argv)

    report = inspect_game_directory(args.exe)
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    prof = report["engine_profile"]
    pe = report["pe"]
    print(f"Target:       {report['exe']}")
    print(f"Engine:       {prof['engine_id']} ({prof['display_name']}) scripts={tuple(prof['scripts'])}")
    print(f"Anti-Cheat:   {report['anti_cheat_files'] or 'None detected'}")
    print(
        f"PE Info:      arch={pe['arch']} size={pe['size']:,} fp={pe['fingerprint']} "
        f"cli={pe['has_cli_header']} text_or_dyn={pe['has_text_or_dynamic_imports']}"
    )
    print(f"Imports ({len(pe['imports'])}): {', '.join(pe['imports'][:20])}")
    print(
        f"Exports:      {pe['export_count']} total | interesting ({len(pe['interesting_exports'])}): "
        f"{', '.join(pe['interesting_exports'][:15])}"
    )
    print(f"Subdirs:      {', '.join(report['subdirs'][:20]) or '(none)'}")
    print(f"DLLs ({len(report['dlls'])}):    {', '.join(report['dlls'][:20]) or '(none)'}")
    print("Archives / Markers:")
    for item in report["archives_and_markers"][:25]:
        print(f"  - {item['path']} ({item['size']:,} B) | {item['magic_ascii']} | {item['magic_hex']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
