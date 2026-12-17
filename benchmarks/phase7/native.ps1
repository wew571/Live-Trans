$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot/../..").Path
foreach ($rev in "b7a7342","e40365e","89bb211") {
    $dir = "$root/outputs/phase7/native-$rev"
    New-Item -ItemType Directory -Force $dir | Out-Null
    tar -xf "$root/outputs/phase7/$rev/core.tar" -C $dir
    if ($LASTEXITCODE) { throw "extract failed" }
    foreach ($item in "models","model","native") {
        if (!(Test-Path "$dir/$item")) {
            New-Item -ItemType Junction -Path "$dir/$item" -Target "$root/$item" | Out-Null
        }
    }
    foreach ($dll in "ocr/live_ocr_gate_v1.dll","translation/qwen_bridge_v4.dll") {
        Copy-Item -LiteralPath "$root/core/$dll" -Destination "$dir/core/$dll"
    }
    py -3.12 "$PSScriptRoot/flows.py" $rev screen native pivot direct
    py -3.12 "$PSScriptRoot/flows.py" $rev hooks native direct
}
