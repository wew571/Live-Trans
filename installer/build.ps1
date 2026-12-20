[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidatePattern('^[0-9]+\.[0-9]+\.[0-9]+$')]
    [string]$Version,
    [string]$Ref = 'HEAD',
    [string]$Iscc = 'ISCC.exe',
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '../outputs/release'),
    [string]$CacheDirectory = (Join-Path $env:LOCALAPPDATA 'Live Trans Build/cache')
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$compiler = (Get-Command $Iscc -CommandType Application).Source
$commit = & git -C $repo rev-parse --verify --end-of-options "$Ref^{commit}"
if ($LASTEXITCODE -ne 0) { throw "Cannot resolve commit $Ref." }

$pythonArchive = 'cpython-3.12.16+20261026-x86_64-pc-windows-msvc-install_only.tar.gz'
$pythonSha256 = '590dfcbe3a34c07301e6332e13e2188b98655cd072b08afa45a7998dc4c22bc5'
$cache = New-Item -ItemType Directory -Path $CacheDirectory -Force
$output = New-Item -ItemType Directory -Path $OutputDirectory -Force
$stage = Join-Path ([IO.Path]::GetTempPath()) ('live-trans-build-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $stage | Out-Null

try {
    $download = Join-Path $cache.FullName $pythonArchive
    if (!(Test-Path -LiteralPath $download)) {
        $pending = Join-Path $stage $pythonArchive
        $asset = $pythonArchive.Replace('+', '%2B')
        Invoke-WebRequest "https://github.com/astral-sh/python-build-standalone/releases/download/20261026/$asset" -OutFile $pending -TimeoutSec 180
        if ((Get-FileHash -LiteralPath $pending).Hash -ne $pythonSha256) {
            throw 'Downloaded CPython archive has an invalid SHA-256 checksum.'
        }
        Move-Item -LiteralPath $pending -Destination $download -Force
    }
    if ((Get-FileHash -LiteralPath $download).Hash -ne $pythonSha256) {
        throw "Invalid CPython archive checksum. Delete $download and retry."
    }

    & tar.exe -xzf $download -C $stage
    if ($LASTEXITCODE -ne 0) { throw 'Could not extract CPython.' }
    $python = Join-Path $stage 'python/python.exe'
    & $python -I -c 'import pip, sys, tkinter, venv; assert sys.version_info[:3] == (3, 12, 16); assert sys.maxsize > 2**32; root = tkinter.Tk(); root.destroy()'
    if ($LASTEXITCODE -ne 0) { throw 'Private CPython runtime check failed.' }

    $sourceArchive = Join-Path $stage 'source.zip'
    # Older release refs predate the optional native accelerators.
    $native = @(& git -C $repo ls-tree -d --name-only $commit -- native/ocr_gate native/qwen)
    if ($LASTEXITCODE -ne 0) { throw "Could not inspect $commit." }
    & git -C $repo archive --format=zip --output=$sourceArchive $commit -- `
        core frontend installer main.py LICENSE @native `
        requirements.txt requirements-live.txt requirements-nodeps.txt
    if ($LASTEXITCODE -ne 0) { throw "Could not export $commit." }
    $source = Join-Path $stage 'source'
    Expand-Archive -LiteralPath $sourceArchive -DestinationPath $source
    if ($native -contains 'native/ocr_gate') {
        & (Join-Path $source 'native/ocr_gate/build.ps1')
        & $python -I -c 'import ctypes, sys; assert ctypes.CDLL(sys.argv[1]).ocr_gate_abi() == 1' (Join-Path $source 'core/ocr/live_ocr_gate_v1.dll')
        if ($LASTEXITCODE -ne 0) { throw 'OCR gate DLL check failed.' }
    }
    if ($native -contains 'native/qwen') {
        $qwenBuild = Join-Path $stage 'qwen-native-build'
        & (Join-Path $source 'native/qwen/build.ps1') -CacheDirectory $cache.FullName -BuildDirectory $qwenBuild
        $qwenDll = Join-Path $source 'core/translation/qwen_bridge_v5.dll'
        & $python -I -c 'import struct, sys; from pathlib import Path; d = Path(sys.argv[1]).read_bytes(); pe = struct.unpack_from("<I", d, 0x3C)[0]; assert d[pe:pe+4] == b"PE\x00\x00"; assert all(sym in d for sym in (b"qwen_bridge_abi", b"start_session", b"abort_session", b"clear_abort", b"llama.dll"))' $qwenDll
        if ($LASTEXITCODE -ne 0) { throw 'Qwen native bridge DLL check failed.' }
    }
    $definition = Join-Path $source 'installer/LiveTrans.iss'
    Set-Content -LiteralPath (Join-Path $source 'installer/app-version.txt') -Encoding ASCII -Value $Version
    & $compiler /Q "/DAppVersion=$Version" "/DAppCommit=$commit" "/DRuntimeDir=$stage\python" "/O$stage" $definition
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed with exit code $LASTEXITCODE." }

    $name = "Live-Trans-Setup-v$Version-win-x64.exe"
    $setup = Join-Path $stage $name
    if ([Diagnostics.FileVersionInfo]::GetVersionInfo($setup).ProductVersion.Trim() -ne $commit) {
        throw 'Installer metadata does not match the exported commit.'
    }
    $hash = (Get-FileHash -LiteralPath $setup).Hash.ToLowerInvariant()
    $checksum = "$setup.sha256"
    Set-Content -LiteralPath $checksum -Encoding ASCII -Value "$hash  $name"
    Move-Item -LiteralPath $setup, $checksum -Destination $output.FullName -Force
    Write-Output "Commit: $commit"
    Write-Output (Join-Path $output.FullName $name)
    Write-Output (Join-Path $output.FullName "$name.sha256")
}
finally {
    # Delete only the unique staging directory created by this build.
    $resolvedStage = (Resolve-Path -LiteralPath $stage).Path
    if ($resolvedStage -eq $stage) {
        Remove-Item -LiteralPath $resolvedStage -Recurse -Force
    }
}
