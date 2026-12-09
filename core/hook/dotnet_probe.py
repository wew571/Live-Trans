"""Clean-room .NET CoreCLR & Framework reflection probe builder (compiled via built-in csc.exe)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from core.hook.detector import has_pe_cli_header

__all__ = [
    "DOTNET_PROBE_CS",
    "ensure_dotnet_probe_binary",
    "find_csc_compiler",
    "find_runtimeconfig_path",
]

# Pure Apache-2.0 clean-room C# 5.0 source compiled by built-in Windows csc.exe
# (/target:library /platform:anycpu) referencing ONLY mscorlib so it loads cleanly
# inside both .NET Framework 4.x (ICLRRuntimeHost::ExecuteInDefaultAppDomain) and
# .NET 5-10 CoreCLR (hostfxr hdt_load_assembly_and_get_function_pointer).
#
# NOTE on argIndex:
#   argIndex is the 0-based TOTAL native argument slot index at the JIT entry point,
#   INCLUDING implicit `this` at slot 0 for instance methods/constructors:
#     - Instance `DialogueBox..ctor(string dialogue)` -> this=0, dialogue=1 -> argIndex = 1
#     - Static `SpriteText.drawString(SpriteBatch b, string s, ...)` -> b=0, s=1 -> argIndex = 1
#     - Instance `SpriteBatch.DrawString(SpriteFont font, string text, ...)` -> this=0, font=1, text=2 -> argIndex = 2
#     - Return-only `DialogueBox.getCurrentString()` -> argIndex = -1, returnKind = "string"
DOTNET_PROBE_CS = r"""
using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace MangaLens.HookProbe
{
    public static class Entry
    {
        private const BindingFlags AllDeclaredFlags =
            BindingFlags.Public |
            BindingFlags.NonPublic |
            BindingFlags.Instance |
            BindingFlags.Static |
            BindingFlags.DeclaredOnly;

        public static int RunCoreClr(IntPtr argPtr, int argByteLen)
        {
            try
            {
                if (argPtr == IntPtr.Zero || argByteLen <= 0)
                {
                    return -1;
                }
                string outPath = Marshal.PtrToStringUni(argPtr, argByteLen / 2);
                if (outPath == null)
                {
                    return -2;
                }
                outPath = outPath.TrimEnd('\0').Trim();
                if (outPath.Length == 0)
                {
                    return -3;
                }
                return DiscoverAndWrite(outPath);
            }
            catch
            {
                return -99;
            }
        }

        public static int RunInFramework(string outPath)
        {
            try
            {
                if (outPath == null)
                {
                    return -1;
                }
                string cleanPath = outPath.TrimEnd('\0').Trim();
                if (cleanPath.Length == 0)
                {
                    return -2;
                }
                return DiscoverAndWrite(cleanPath);
            }
            catch
            {
                return -99;
            }
        }

        private static int DiscoverAndWrite(string outPath)
        {
            try
            {
                System.Threading.Thread.CurrentThread.IsBackground = true;
            }
            catch
            {
            }

            List<string> jsonItems = new List<string>();
            Dictionary<string, bool> seenHandles = new Dictionary<string, bool>();

            Assembly[] assemblies;
            try
            {
                assemblies = AppDomain.CurrentDomain.GetAssemblies();
            }
            catch
            {
                assemblies = new Assembly[0];
            }

            for (int a = 0; a < assemblies.Length; a++)
            {
                Assembly asm = assemblies[a];
                if (asm == null)
                {
                    continue;
                }

                bool isDynamic = false;
                try
                {
                    isDynamic = asm.IsDynamic;
                }
                catch
                {
                }
                if (isDynamic)
                {
                    continue;
                }

                Type[] types = null;
                try
                {
                    types = asm.GetTypes();
                }
                catch (ReflectionTypeLoadException ex)
                {
                    types = ex.Types;
                }
                catch
                {
                    types = null;
                }

                if (types == null)
                {
                    continue;
                }

                for (int tIdx = 0; tIdx < types.Length; tIdx++)
                {
                    Type t = types[tIdx];
                    if (t == null)
                    {
                        continue;
                    }
                    try
                    {
                        if (t.IsInterface || t.ContainsGenericParameters)
                        {
                            continue;
                        }
                        InspectType(t, jsonItems, seenHandles);
                    }
                    catch
                    {
                    }
                }
            }

            StringBuilder sb = new StringBuilder();
            sb.Append('[');
            for (int i = 0; i < jsonItems.Count; i++)
            {
                if (i > 0)
                {
                    sb.Append(',');
                }
                sb.Append(jsonItems[i]);
            }
            sb.Append(']');

            string dir = Path.GetDirectoryName(outPath);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir))
            {
                Directory.CreateDirectory(dir);
            }
            File.WriteAllText(outPath, sb.ToString(), new UTF8Encoding(false));
            return 0;
        }

        private static void InspectType(
            Type t,
            List<string> jsonItems,
            Dictionary<string, bool> seenHandles)
        {
            string fullName = t.FullName;
            if (string.IsNullOrEmpty(fullName))
            {
                return;
            }

            if (fullName == "StardewValley.Menus.DialogueBox")
            {
                InspectDialogueBox(t, jsonItems, seenHandles);
                return;
            }

            if (fullName == "StardewValley.BellsAndWhistles.SpriteText")
            {
                InspectSpriteText(t, jsonItems, seenHandles);
                return;
            }

            if (fullName == "TMPro.TMP_Text" ||
                fullName == "TMPro.TextMeshProUGUI" ||
                fullName == "TMPro.TextMeshPro")
            {
                InspectSingleArgSetter(
                    t,
                    new string[] { "set_text", "SetText" },
                    "dotnet:TMP_Text.set_text",
                    ".NET \u00b7 TextMeshPro (set_text)",
                    88,
                    false,
                    true,
                    jsonItems,
                    seenHandles);
                return;
            }

            if (fullName == "UnityEngine.UI.Text" || fullName == "UnityEngine.TextMesh")
            {
                InspectSingleArgSetter(
                    t,
                    new string[] { "set_text" },
                    "dotnet:UnityUI.set_text",
                    ".NET \u00b7 Unity UI (set_text)",
                    88,
                    false,
                    true,
                    jsonItems,
                    seenHandles);
                return;
            }

            if (fullName == "Godot.Label")
            {
                InspectSingleArgSetter(
                    t,
                    new string[] { "SetText", "set_Text", "set_text" },
                    "dotnet:Godot.Label.SetText",
                    ".NET \u00b7 Godot Label (SetText)",
                    88,
                    false,
                    true,
                    jsonItems,
                    seenHandles);
                return;
            }

            if (fullName == "Godot.RichTextLabel")
            {
                InspectSingleArgSetter(
                    t,
                    new string[] {
                        "SetText", "set_Text", "set_text",
                        "AppendText", "append_text",
                        "AddText", "add_text",
                        "ParseBbcode", "parse_bbcode"
                    },
                    "dotnet:Godot.RichTextLabel",
                    ".NET \u00b7 Godot RichTextLabel",
                    88,
                    false,
                    true,
                    jsonItems,
                    seenHandles);
                return;
            }

            if (fullName == "Microsoft.Xna.Framework.Graphics.SpriteBatch" ||
                fullName == "MonoGame.Extended.BitmapFonts.BitmapFontExtensions" ||
                fullName == "FontStashSharp.SpriteBatchExtensions")
            {
                InspectSpriteBatchDrawString(t, jsonItems, seenHandles);
                return;
            }
        }

        private static void InspectDialogueBox(
            Type t,
            List<string> jsonItems,
            Dictionary<string, bool> seenHandles)
        {
            ConstructorInfo[] ctors = t.GetConstructors(AllDeclaredFlags);
            for (int i = 0; i < ctors.Length; i++)
            {
                ConstructorInfo ctor = ctors[i];
                if (ctor == null || ctor.IsStatic || ctor.ContainsGenericParameters)
                {
                    continue;
                }
                string argKind;
                int paramIdx = FindTextParamIndex(ctor.GetParameters(), out argKind);
                if (paramIdx < 0 || argKind != "string")
                {
                    continue;
                }
                TryAddMethod(
                    ctor,
                    "dotnet:StardewValley.DialogueBox",
                    ".NET \u00b7 H\u1ed9p tho\u1ea1i (DialogueBox)",
                    "DialogueBox..ctor",
                    1 + paramIdx,
                    false,
                    "string",
                    "",
                    false,
                    98,
                    true,
                    jsonItems,
                    seenHandles);
            }

            MethodInfo[] methods = t.GetMethods(AllDeclaredFlags);
            for (int i = 0; i < methods.Length; i++)
            {
                MethodInfo m = methods[i];
                if (m == null || m.IsAbstract || m.ContainsGenericParameters)
                {
                    continue;
                }
                if (!m.IsStatic &&
                    m.Name == "getCurrentString" &&
                    m.GetParameters().Length == 0 &&
                    m.ReturnType != null &&
                    m.ReturnType.FullName == "System.String")
                {
                    TryAddMethod(
                        m,
                        "dotnet:StardewValley.DialogueBox",
                        ".NET \u00b7 H\u1ed9p tho\u1ea1i (DialogueBox)",
                        "DialogueBox.getCurrentString",
                        -1,
                        false,
                        "none",
                        "string",
                        false,
                        98,
                        true,
                        jsonItems,
                        seenHandles);
                }
            }
        }

        private static void InspectSpriteText(
            Type t,
            List<string> jsonItems,
            Dictionary<string, bool> seenHandles)
        {
            MethodInfo[] methods = t.GetMethods(AllDeclaredFlags);
            for (int i = 0; i < methods.Length; i++)
            {
                MethodInfo m = methods[i];
                if (m == null || m.IsAbstract || m.ContainsGenericParameters)
                {
                    continue;
                }
                if (!m.Name.StartsWith("drawString", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }
                if (!HasSafeReturnLayout(m))
                {
                    continue;
                }
                string argKind;
                int paramIdx = FindTextParamIndex(m.GetParameters(), out argKind);
                if (paramIdx < 0)
                {
                    continue;
                }
                int nativeArgIdx = (m.IsStatic ? 0 : 1) + paramIdx;
                TryAddMethod(
                    m,
                    "dotnet:SpriteText." + m.Name,
                    ".NET \u00b7 Bi\u1ec3u ng\u1eef (SpriteText)",
                    "SpriteText." + m.Name,
                    nativeArgIdx,
                    m.IsStatic,
                    argKind,
                    "",
                    true,
                    90,
                    false,
                    jsonItems,
                    seenHandles);
            }
        }

        private static void InspectSingleArgSetter(
            Type t,
            string[] allowedNames,
            string streamPrefix,
            string label,
            int priority,
            bool autoSelect,
            bool splitByCaller,
            List<string> jsonItems,
            Dictionary<string, bool> seenHandles)
        {
            MethodInfo[] methods = t.GetMethods(AllDeclaredFlags);
            for (int i = 0; i < methods.Length; i++)
            {
                MethodInfo m = methods[i];
                if (m == null || m.IsAbstract || m.ContainsGenericParameters)
                {
                    continue;
                }
                bool matched = false;
                for (int n = 0; n < allowedNames.Length; n++)
                {
                    if (m.Name == allowedNames[n])
                    {
                        matched = true;
                        break;
                    }
                }
                if (!matched || !HasSafeReturnLayout(m))
                {
                    continue;
                }
                ParameterInfo[] ps = m.GetParameters();
                if (ps.Length == 0 || ps[0].ParameterType == null)
                {
                    continue;
                }
                string pFull = ps[0].ParameterType.FullName;
                string argKind = null;
                if (pFull == "System.String")
                {
                    argKind = "string";
                }
                else if (pFull == "System.Text.StringBuilder")
                {
                    argKind = "stringbuilder";
                }
                if (argKind == null)
                {
                    continue;
                }
                int nativeArgIdx = m.IsStatic ? 0 : 1;
                TryAddMethod(
                    m,
                    streamPrefix,
                    label,
                    t.Name + "." + m.Name,
                    nativeArgIdx,
                    m.IsStatic,
                    argKind,
                    "",
                    splitByCaller,
                    priority,
                    autoSelect,
                    jsonItems,
                    seenHandles);
            }
        }

        private static void InspectSpriteBatchDrawString(
            Type t,
            List<string> jsonItems,
            Dictionary<string, bool> seenHandles)
        {
            MethodInfo[] methods = t.GetMethods(AllDeclaredFlags);
            for (int i = 0; i < methods.Length; i++)
            {
                MethodInfo m = methods[i];
                if (m == null || m.IsAbstract || m.ContainsGenericParameters)
                {
                    continue;
                }
                if (m.Name != "DrawString" || !HasSafeReturnLayout(m))
                {
                    continue;
                }
                string argKind;
                int paramIdx = FindTextParamIndex(m.GetParameters(), out argKind);
                if (paramIdx < 0)
                {
                    continue;
                }
                int nativeArgIdx = (m.IsStatic ? 0 : 1) + paramIdx;
                TryAddMethod(
                    m,
                    "dotnet:SpriteBatch.DrawString",
                    ".NET \u00b7 V\u1ebd ch\u1eef (SpriteBatch.DrawString)",
                    "SpriteBatch.DrawString",
                    nativeArgIdx,
                    m.IsStatic,
                    argKind,
                    "",
                    true,
                    82,
                    false,
                    jsonItems,
                    seenHandles);
            }
        }

        private static bool HasSafeReturnLayout(MethodInfo m)
        {
            Type ret = m.ReturnType;
            if (ret == null || ret == typeof(void))
            {
                return true;
            }
            if (!ret.IsValueType || ret.IsPrimitive || ret.IsEnum)
            {
                return true;
            }
            return false;
        }

        private static int FindTextParamIndex(ParameterInfo[] ps, out string argKind)
        {
            argKind = "";
            if (ps == null)
            {
                return -1;
            }
            for (int i = 0; i < ps.Length; i++)
            {
                Type pt = ps[i].ParameterType;
                if (pt == null || pt.IsByRef)
                {
                    continue;
                }
                string fn = pt.FullName;
                if (fn == "System.String")
                {
                    argKind = "string";
                    return i;
                }
                if (fn == "System.Text.StringBuilder")
                {
                    argKind = "stringbuilder";
                    return i;
                }
            }
            return -1;
        }

        private static void TryAddMethod(
            MethodBase m,
            string stream,
            string label,
            string hook,
            int argIndex,
            bool isStatic,
            string argKind,
            string returnKind,
            bool splitByCaller,
            int priority,
            bool autoSelect,
            List<string> jsonItems,
            Dictionary<string, bool> seenHandles)
        {
            try
            {
                RuntimeMethodHandle handle = m.MethodHandle;
                RuntimeHelpers.PrepareMethod(handle);
                IntPtr fnPtr = handle.GetFunctionPointer();
                IntPtr mhVal = handle.Value;
                if (fnPtr == IntPtr.Zero || mhVal == IntPtr.Zero)
                {
                    return;
                }

                string mhHex = FormatPtrHex(mhVal);
                string dedupKey = mhHex + "|" + stream + "|" + argIndex.ToString() + "|" + returnKind;
                if (seenHandles.ContainsKey(dedupKey))
                {
                    return;
                }
                seenHandles[dedupKey] = true;

                string addrHex = FormatPtrHex(fnPtr);
                StringBuilder obj = new StringBuilder();
                obj.Append('{');
                AppendJsonStringProp(obj, "stream", stream, true);
                AppendJsonStringProp(obj, "label", label, false);
                AppendJsonStringProp(obj, "hook", hook, false);
                AppendJsonStringProp(obj, "addr", addrHex, false);
                AppendJsonStringProp(obj, "methodHandle", mhHex, false);
                obj.Append(",\"argIndex\":").Append(argIndex);
                obj.Append(",\"isStatic\":").Append(isStatic ? "true" : "false");
                AppendJsonStringProp(obj, "argKind", argKind, false);
                AppendJsonStringProp(obj, "returnKind", returnKind, false);
                obj.Append(",\"splitByCaller\":").Append(splitByCaller ? "true" : "false");
                obj.Append(",\"priority\":").Append(priority);
                obj.Append(",\"autoSelect\":").Append(autoSelect ? "true" : "false");
                obj.Append('}');
                jsonItems.Add(obj.ToString());
            }
            catch
            {
            }
        }

        private static string FormatPtrHex(IntPtr p)
        {
            if (IntPtr.Size == 4)
            {
                uint u32 = (uint)p.ToInt32();
                return "0x" + u32.ToString("x");
            }
            ulong u64 = (ulong)p.ToInt64();
            return "0x" + u64.ToString("x");
        }

        private static void AppendJsonStringProp(
            StringBuilder sb,
            string key,
            string val,
            bool isFirst)
        {
            if (!isFirst)
            {
                sb.Append(',');
            }
            sb.Append('"').Append(EscapeJson(key)).Append("\":\"");
            sb.Append(EscapeJson(val == null ? "" : val)).Append('"');
        }

        private static string EscapeJson(string s)
        {
            if (string.IsNullOrEmpty(s))
            {
                return "";
            }
            StringBuilder sb = new StringBuilder(s.Length + 8);
            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i];
                switch (c)
                {
                    case '\\':
                        sb.Append("\\\\");
                        break;
                    case '"':
                        sb.Append("\\\"");
                        break;
                    case '\n':
                        sb.Append("\\n");
                        break;
                    case '\r':
                        sb.Append("\\r");
                        break;
                    case '\t':
                        sb.Append("\\t");
                        break;
                    default:
                        if (c < 0x20)
                        {
                            sb.Append("\\u");
                            sb.Append(((int)c).ToString("x4"));
                        }
                        else
                        {
                            sb.Append(c);
                        }
                        break;
                }
            }
            return sb.ToString();
        }
    }
}
"""


def find_csc_compiler() -> Path | None:
    """Locate built-in Windows .NET Framework v4.0.30319 csc.exe (64-bit preferred)."""
    system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
    root = Path(system_root)
    candidates = (
        root / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe",
        root / "Microsoft.NET" / "Framework" / "v4.0.30319" / "csc.exe",
    )
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def ensure_dotnet_probe_binary(cache_dir: Path) -> Path | None:
    """Return a cached, validated AnyCPU .NET probe DLL, compiling via csc.exe if needed."""
    try:
        cache_path = Path(cache_dir)
    except (TypeError, ValueError):
        return None

    digest = hashlib.sha256(DOTNET_PROBE_CS.encode("utf-8")).hexdigest()[:16]
    dll_name = f"dotnet_probe_{digest}.dll"
    dll_path = cache_path / dll_name

    try:
        if dll_path.is_file() and has_pe_cli_header(dll_path):
            return dll_path
    except OSError:
        pass

    csc_path = find_csc_compiler()
    if csc_path is None:
        return None

    temp_build_dir: Path | None = None
    try:
        cache_path.mkdir(parents=True, exist_ok=True)
        # Compile inside an isolated subdirectory using the EXACT final DLL filename
        # so csc.exe embeds AssemblyDef.Name == f"dotnet_probe_{digest}" (required by
        # CoreCLR hdt_load_assembly_and_get_function_pointer's assembly-qualified type lookup).
        temp_build_dir = Path(tempfile.mkdtemp(prefix=".probe_build_", dir=cache_path))
        temp_cs = temp_build_dir / f"dotnet_probe_{digest}.cs"
        temp_dll = temp_build_dir / dll_name
        temp_cs.write_text(DOTNET_PROBE_CS, encoding="utf-8-sig")

        proc = subprocess.run(
            [
                str(csc_path),
                "/nologo",
                "/optimize+",
                "/target:library",
                "/platform:anycpu",
                f"/out:{temp_dll}",
                str(temp_cs),
            ],
            capture_output=True,
            timeout=30,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0 or not temp_dll.is_file() or not has_pe_cli_header(temp_dll):
            return None

        try:
            os.replace(temp_dll, dll_path)
        except OSError:
            if dll_path.is_file() and has_pe_cli_header(dll_path):
                return dll_path
            return None

        return dll_path if has_pe_cli_header(dll_path) else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    finally:
        if temp_build_dir is not None:
            shutil.rmtree(temp_build_dir, ignore_errors=True)


def _collect_dir_runtimeconfigs(directory: Path) -> tuple[list[Path], list[Path]]:
    all_configs: list[Path] = []
    non_dev_configs: list[Path] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        lower_name = entry.name.lower()
        if lower_name.endswith(".runtimeconfig.json"):
            all_configs.append(entry)
            if not lower_name.endswith(".runtimeconfig.dev.json") and not lower_name.endswith(
                ".dev.runtimeconfig.json"
            ):
                non_dev_configs.append(entry)
    return all_configs, non_dev_configs


def find_runtimeconfig_path(game_exe: Path) -> Path | None:
    """Resolve <stem>.runtimeconfig.json or a single unambiguous *.runtimeconfig.json beside game_exe or in Godot 4 data_*."""
    try:
        exe_path = Path(game_exe)
        game_dir = exe_path.parent
        if not game_dir.is_dir():
            return None

        stem_cfg_name = f"{exe_path.stem}.runtimeconfig.json"
        exact = game_dir / stem_cfg_name
        if exact.is_file():
            return exact

        all_configs, non_dev_configs = _collect_dir_runtimeconfigs(game_dir)
        if len(non_dev_configs) == 1:
            return non_dev_configs[0]
        if len(all_configs) == 1:
            return all_configs[0]
        if all_configs:
            return None

        data_dirs: list[Path] = []
        for entry in sorted(game_dir.iterdir(), key=lambda p: p.name.lower()):
            try:
                if entry.is_dir() and entry.name.lower().startswith("data_"):
                    data_dirs.append(entry)
            except OSError:
                continue

        if not data_dirs:
            return None

        exact_sub_matches: list[Path] = []
        sub_all_configs: list[Path] = []
        sub_non_dev_configs: list[Path] = []
        for data_dir in data_dirs:
            sub_exact = data_dir / stem_cfg_name
            try:
                if sub_exact.is_file():
                    exact_sub_matches.append(sub_exact)
            except OSError:
                pass
            try:
                d_all, d_non_dev = _collect_dir_runtimeconfigs(data_dir)
            except OSError:
                continue
            sub_all_configs.extend(d_all)
            sub_non_dev_configs.extend(d_non_dev)

        if len(exact_sub_matches) == 1:
            return exact_sub_matches[0]
        if len(sub_non_dev_configs) == 1:
            return sub_non_dev_configs[0]
        if len(sub_all_configs) == 1:
            return sub_all_configs[0]
        return None
    except (OSError, TypeError, ValueError):
        return None
