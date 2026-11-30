# NeuroTrace Round 9: external validation on the Italian Parkinson's Voice and Speech dataset (rules in the
# docstring of voice_audit/scripts/r9_external.py). Needs the dataset unzipped in voice_audit/data/italian_pvs and
# the Round 7-8 checkpoints. Keeps the laptop awake while running. Refuses to overwrite finished outputs.
$ErrorActionPreference = "Stop"
$py = "$PSScriptRoot\.venv-round6\Scripts\python.exe"
$env:PYTHONWARNINGS = "ignore"
$env:PYTHONIOENCODING = "utf-8"
Add-Type -Name P -Namespace K -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[K.P]::SetThreadExecutionState([uint32]2147483651) | Out-Null
$voice = "$env:DATA_ROOT\neurotrace\voice_audit\scripts"
$log = "$env:DATA_ROOT\neurotrace\voice_audit\checkpoints\round9\r9_external.log"
Push-Location $voice
try {
    & $py -u r9_external.py > $log 2>&1
    if ($LASTEXITCODE -ne 0) { throw "r9_external.py failed with exit code $LASTEXITCODE (see $log)" }
    & $py -u r9_diag_silence.py      # post-hoc session-confound diagnostic (labelled as post hoc)
    if ($LASTEXITCODE -ne 0) { throw "r9_diag_silence.py failed" }
    & $py -u r9_figure.py
    if ($LASTEXITCODE -ne 0) { throw "r9_figure.py failed" }
    & $py -u r9b_check.py            # Round 9b: speech vs recording conditions (needs statsmodels)
    if ($LASTEXITCODE -ne 0) { throw "r9b_check.py failed" }
} finally {
    Pop-Location
}
Write-Host "Round 9 finished"
