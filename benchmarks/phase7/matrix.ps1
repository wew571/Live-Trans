$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:P7_ROUNDS = "1"
$revisions = "b7a7342","e40365e","89bb211"
& "$PSScriptRoot/prepare.ps1"
foreach ($s in $revisions) {
    py -3.12 "$PSScriptRoot/p7.py" $s components default
    py -3.12 "$PSScriptRoot/p7.py" $s models default
}
foreach ($s in $revisions) {
    py -3.12 "$PSScriptRoot/flows.py" $s screen default pivot direct
    py -3.12 "$PSScriptRoot/flows.py" $s hooks default pivot direct
    py -3.12 "$PSScriptRoot/locator.py" $s locate default
}
foreach ($s in $revisions) {
    foreach ($profile in "cpu2","cpu4") {
        py -3.12 "$PSScriptRoot/p7.py" $s components $profile
        py -3.12 "$PSScriptRoot/flows.py" $s screen $profile pivot
    }
}
foreach ($s in $revisions) {
    py -3.12 "$PSScriptRoot/flows.py" $s vision default q4 q4fast q5 q5fast-large
}
& "$PSScriptRoot/native.ps1"
foreach ($s in $revisions) {
    py -3.12 "$PSScriptRoot/stress.py" $s stress default
}
$env:P7_ROUNDS = "3"
foreach ($s in "89bb211","e40365e","b7a7342") {
    py -3.12 "$PSScriptRoot/flows.py" $s screen cpu2_repeat pivot
}
foreach ($s in "89bb211","e40365e","b7a7342") {
    py -3.12 "$PSScriptRoot/flows.py" $s screen http_repeat direct
}
py -3.12 "$PSScriptRoot/report.py"
