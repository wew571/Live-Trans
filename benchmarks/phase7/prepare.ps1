$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot/../..").Path
foreach ($rev in "b7a7342","e40365e","89bb211") {
    $dir = "$root/outputs/phase7/$rev"
    New-Item -ItemType Directory -Force $dir | Out-Null
    git -C $root archive --output="$dir/core.tar" $rev core
    if ($LASTEXITCODE) { throw "git archive failed" }
    tar -xf "$dir/core.tar" -C $dir
    if ($LASTEXITCODE) { throw "extract failed" }
    foreach ($item in "models","model","native") {
        if (!(Test-Path "$dir/$item")) {
            New-Item -ItemType Junction -Path "$dir/$item" -Target "$root/$item" | Out-Null
        }
    }
}
