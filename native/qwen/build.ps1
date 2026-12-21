[CmdletBinding()]
param(
    [string]$CacheDirectory = (Join-Path $env:LOCALAPPDATA 'Live Trans Build/cache'),
    [string]$BuildDirectory = ''
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$headerCache = Join-Path $CacheDirectory 'llama-b13024-headers'
New-Item -ItemType Directory -Force -Path $headerCache | Out-Null

$out = if ($BuildDirectory) { $BuildDirectory } else { Join-Path $repo 'outputs/native7' }
New-Item -ItemType Directory -Force -Path $out | Out-Null

$vs = ''
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
if (Test-Path -LiteralPath $vswhere) {
    $vs = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
}
if (-not $vs) {
    $fallback = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
    if (Test-Path -LiteralPath $fallback) { $vs = $fallback }
}
if (-not $vs) {
    throw 'Visual Studio Build Tools with C++ x64 workload not found.'
}
Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null

$headers = @(
    @{ Name = 'llama';        Dir = 'include';      Sha256 = 'c959c06ffe64453f92101420bcd152dae5874a7751232b84679bb637322580a0' },
    @{ Name = 'ggml';         Dir = 'ggml/include'; Sha256 = 'b9d78326a718c78caadb2d64663026853f3995587bbce6faf1a35baf1057cbc1' },
    @{ Name = 'ggml-alloc';   Dir = 'ggml/include'; Sha256 = 'd114067f9099c4a0e2bbc0625c676d4894d9cf0ea27168ee072c7de0e71bb51d' },
    @{ Name = 'ggml-backend'; Dir = 'ggml/include'; Sha256 = '31879e16308b7894f2156d34d0fb4fbf62e919c11799ebe656e5f9b2d2415052' },
    @{ Name = 'ggml-cpu';     Dir = 'ggml/include'; Sha256 = '316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e' },
    @{ Name = 'ggml-opt';     Dir = 'ggml/include'; Sha256 = '3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2' },
    @{ Name = 'gguf';         Dir = 'ggml/include'; Sha256 = '108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa' }
)

foreach ($h in $headers) {
    $file = "$($h.Name).h"
    $cached = Join-Path $headerCache $file
    $needsFetch = -not (Test-Path -LiteralPath $cached) -or ((Get-FileHash -LiteralPath $cached -Algorithm SHA256).Hash.ToLowerInvariant() -ne $h.Sha256)
    if ($needsFetch) {
        $existing = Join-Path $out $file
        if ((Test-Path -LiteralPath $existing) -and ((Get-FileHash -LiteralPath $existing -Algorithm SHA256).Hash.ToLowerInvariant() -eq $h.Sha256)) {
            Copy-Item -LiteralPath $existing -Destination $cached -Force
        } else {
            $tmp = Join-Path $out "$file.tmp"
            $url = "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13024/$($h.Dir)/$file"
            & curl.exe -fsSL $url -o $tmp
            if ($LASTEXITCODE -ne 0) { throw "Download failed for $file" }
            $actual = (Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actual -ne $h.Sha256) {
                Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
                throw "Checksum mismatch for $file (expected $($h.Sha256), got $actual)"
            }
            Move-Item -LiteralPath $tmp -Destination $cached -Force
        }
    }
}

$def = Join-Path $PSScriptRoot 'llama_b13024.def'
if (-not (Test-Path -LiteralPath $def)) { throw "Missing $def" }
$llamaLib = Join-Path $out 'llama.lib'
& lib.exe /nologo "/def:$def" /machine:x64 "/out:$llamaLib"
if ($LASTEXITCODE -ne 0) { throw 'Import library generation failed.' }

$bridgeSrc = Join-Path $PSScriptRoot 'bridge.cpp'
$bridgeObj = Join-Path $out 'bridge_v7.obj'
$bridgeDll = Join-Path $out 'bridge_v7.dll'
$bridgeLib = Join-Path $out 'bridge_v7.lib'
& cl.exe /nologo /O2 /MT /LD /EHsc /std:c++17 "/I$headerCache" "/I$PSScriptRoot" $bridgeSrc $llamaLib "/Fo$bridgeObj" "/Fe$bridgeDll" /link "/IMPLIB:$bridgeLib"
if ($LASTEXITCODE -ne 0) { throw 'Compilation failed.' }

$destination = Join-Path $repo 'core/translation/qwen_bridge_v7.dll'
Copy-Item -LiteralPath $bridgeDll -Destination $destination -Force
