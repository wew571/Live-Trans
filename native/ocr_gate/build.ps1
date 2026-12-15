# Build for baseline Windows x64, including machines without AVX2.
$ErrorActionPreference = 'Stop'
$manifest = Join-Path $PSScriptRoot 'Cargo.toml'
$target = Join-Path $PSScriptRoot 'target'
& cargo rustc --manifest-path $manifest --target-dir $target --target x86_64-pc-windows-msvc --release --locked --offline -- -C target-cpu=x86-64
if ($LASTEXITCODE -ne 0) { throw 'Could not compile the OCR gate.' }

$library = Join-Path $target 'x86_64-pc-windows-msvc/release/live_ocr_gate.dll'
$destination = Join-Path $PSScriptRoot '../../core/ocr/live_ocr_gate_v1.dll'
Copy-Item -LiteralPath $library -Destination $destination -Force
