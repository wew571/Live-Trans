# SPDX-License-Identifier: GPL-3.0-only
"""Rebuild MangaLens's LunaHook bundle from its accompanying source archives."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


LUNA_SOURCE = "LunaTranslator-dade058de61b797f90e97aa03d2a23763d3d5b77"
MINHOOK_SOURCE = "minhook-b4289327718fb9dacf3294a3739db86527e51913"
UCHARDET_SOURCE = "uchardet-06029ec3340cdf6bf9a6a537dafb3f39eda0560e"
ARCHIVE_SHA256 = {
    LUNA_SOURCE: "afa5eebe4d8c352702b50b13e5f66bfb91c2a83d0c2080941e964f0b6c42510c",
    MINHOOK_SOURCE: "dcb13feddc23a674ef37e96ccfa9b996f367cea70d0902953c98f4eaad5ba032",
    UCHARDET_SOURCE: "dc0c29f2eea5d6b34d0b1ce1e097e56bc5422aec837afa8937069383645a0e81",
}
MSVC_VERSION = "14.44.35207"
WINDOWS_SDK = "10.0.26100.0"
BUNDLE = Path(__file__).resolve().parent


def verify(path, expected):
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != expected:
            raise ValueError(f"Incorrect SHA-256 for {path}")


def find_vcvars():
    installer = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    result = subprocess.run(
        [str(installer), "-latest", "-products", "*", "-requires",
         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
        check=True, capture_output=True, text=True,
    )
    if not result.stdout.strip():
        raise RuntimeError("Install Visual Studio Build Tools with the x86 and x64 C++ tools.")
    return Path(result.stdout.strip()) / "VC/Auxiliary/Build/vcvarsall.bat"


def write_if_changed(path, data):
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def build_helpers(upstream, work):
    vcvars = find_vcvars()
    source = upstream / "src/NativeImpl/LunaSubprocess/dllinject.cpp"
    original = source.read_text(encoding="utf-8")
    attach = original[original.index("int dllinjectwmain("):]
    excluded_call = "        bypass_wolf_WinVerifyTrust(hProcess, pid);\n"
    if attach.count(excluded_call) != 1:
        raise RuntimeError("The upstream attach function no longer matches the pinned source.")
    attach = attach.replace(excluded_call, "")
    wrapper = (BUNDLE / "attach_main.cpp").read_text(encoding="utf-8")
    work.mkdir()
    (work / "attach.cpp").write_text(wrapper + "\n" + attach, encoding="utf-8")
    for arch, bits in (("amd64_x86", 32), ("amd64", 64)):
        build = work / "compile.cmd"
        build.write_text(
            f'@call "{vcvars}" {arch} {WINDOWS_SDK} -vcvars_ver={MSVC_VERSION} || exit /b 1\n'
            f'@cl /nologo /std:c++17 /utf-8 /MT /O2 /EHsc /DUNICODE /D_UNICODE /Brepro '
            f'attach.cpp /Fe:LunaAttach{bits}.exe\n',
            encoding="utf-8",
        )
        subprocess.run(["cmd.exe", "/d", "/c", build.name], cwd=work, check=True)


def adapt_upstream(project):
    config = project / "CMakeLists.txt"
    code = config.read_text(encoding="utf-8")
    config.write_text(code.replace("add_compile_options(/MP)", "add_compile_options(/MP3)"), encoding="utf-8")
    for name in ("engine32/Bakin.cpp", "engines/python/python.cpp"):
        source = project / "LunaHook" / name
        code = source.read_text(encoding="utf-8")
        code = code.replace("#include <atlbase.h>", "#include <wrl/client.h>\n\nusing Microsoft::WRL::ComPtr;")
        code = code.replace("CComPtr<", "ComPtr<")
        code = code.replace("(void **)&host", "reinterpret_cast<void **>(host.GetAddressOf())")
        code = code.replace("reinterpret_cast<IUnknown **>(&dwrite_factory)",
                            "reinterpret_cast<IUnknown **>(dwrite_factory.GetAddressOf())")
        code = code.replace("loader.QueryInterface(&local_loader)", "loader.As(&local_loader)")
        source.write_text(code, encoding="utf-8")


def build_luna(cmake, upstream, work, arch, *, dependency, host):
    project = upstream / "src/NativeImpl/LunaHook"
    build = work / "build"
    hook_flag, host_flag = ("OFF", "ON") if host else ("ON", "OFF")
    dependency_name = "UCHARDET" if host else "MINHOOK"
    subprocess.run(
        [cmake, "-S", project, "-B", build, "-G", "Visual Studio 17 2022",
         "-A", f"{arch},version={WINDOWS_SDK}", "-T", f"v143,host=x64,version={MSVC_VERSION}",
         f"-DBUILD_HOST={host_flag}", f"-DBUILD_HOOK={hook_flag}", "-DBUILD_GUI=OFF", "-DWIN10ABOVE=ON",
         "-DWINXP=OFF", "-DUSE_VC_LTL=OFF", f"-DFETCHCONTENT_SOURCE_DIR_{dependency_name}={dependency}"],
        check=True,
    )
    subprocess.run(
        [cmake, "--build", build, "--config", "Release", "--target", "LunaHostDll" if host else "LunaHook",
         "--parallel", "2"],
        check=True,
    )
    return project / "builds/Release_win10"


def prepare(cmake, output):
    archives = {name: BUNDLE / f"{name}.zip" for name in ARCHIVE_SHA256}
    for name, archive in archives.items():
        verify(archive, ARCHIVE_SHA256[name])
    with TemporaryDirectory(prefix="mlhook-") as temporary:
        work = Path(temporary)
        for name in (MINHOOK_SOURCE, UCHARDET_SOURCE):
            with ZipFile(archives[name]) as source:
                source.extractall(work)

        native_files = {}
        for name, arch, names in (
            ("host", "x64", ("LunaHost64.dll",)),
            ("hook32", "Win32", ("LunaHook32.dll", "LunaTmpFontLoader.dll", "BakinClrHelper.dll")),
            ("hook64", "x64", ("LunaHook64.dll",)),
        ):
            stage = work / name
            with ZipFile(archives[LUNA_SOURCE]) as source:
                source.extractall(stage)
            upstream = stage / LUNA_SOURCE
            adapt_upstream(upstream / "src/NativeImpl/LunaHook")
            host = name == "host"
            dependency = UCHARDET_SOURCE if host else MINHOOK_SOURCE
            built = build_luna(cmake, upstream, stage, arch, dependency=work / dependency, host=host)
            native_files.update({f"LunaHook/{file}": built / file for file in names})

        helpers = work / "helpers"
        build_helpers(upstream, helpers)
        native_files.update({file: helpers / file for file in ("LunaAttach32.exe", "LunaAttach64.exe")})

        output.mkdir(parents=True, exist_ok=True)
        (output / "LunaHook").mkdir(exist_ok=True)
        checksums = []
        for file, built in sorted(native_files.items()):
            data = built.read_bytes()
            write_if_changed(output / file, data)
            checksums.append(f"{hashlib.sha256(data).hexdigest()}  {file}\n")
        write_if_changed(output / "native-checksums.sha256", "".join(checksums).encode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmake", default="cmake", help="Path to the CMake executable")
    parser.add_argument("--output", type=Path, default=BUNDLE)
    args = parser.parse_args()
    prepare(args.cmake, args.output)
