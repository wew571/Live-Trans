$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot/../..")
$vs = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
$out = "outputs/native7"
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($name in "llama","ggml","ggml-alloc","ggml-backend","ggml-cpu","ggml-opt","gguf") {
    $dir = if ($name -eq "llama") { "include" } else { "ggml/include" }
    curl.exe -fsSL "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13024/$dir/$name.h" -o "$out/$name.h"
    if ($LASTEXITCODE) { throw "Download failed for $name" }
}
$exports = dumpbin.exe /exports models/live-qwen-runtime/b13024-vulkan/llama.dll |
    ForEach-Object { if ($_ -match '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(llama_\w+)') { $Matches[1] } }
if (!$exports) { throw "No llama exports" }
@("LIBRARY llama.dll", "EXPORTS") + $exports | Set-Content "$out/llama.def" -Encoding ascii
lib.exe /nologo /def:$out/llama.def /machine:x64 /out:$out/llama.lib
if ($LASTEXITCODE) { throw "Import library failed" }
cl.exe /nologo /O2 /LD /EHsc /std:c++17 /I$out native/qwen/bridge.cpp $out/llama.lib /Fo$out/bridge.obj /Fe$out/bridge_v3.dll /link /IMPLIB:$out/bridge_v3.lib
if ($LASTEXITCODE) { throw "Compilation failed" }
Copy-Item "$out/bridge_v3.dll" core/translation/qwen_bridge_v3.dll -Force
