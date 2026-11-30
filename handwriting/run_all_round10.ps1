# NeuroTrace Round 10 (rules in the docstrings of paper_round10_hw.py, voice_audit/scripts/paper_round10_voice.py,
# voice_audit/scripts/r10b_robust.py and ROUND10_NEUROVOZ_PROTOCOL.md). Keeps the laptop awake while running.
# Usage: run_all_round10.ps1 -Part voice | hw_zham | hw_meander | robust | report | all
param([string]$Part = "all")
$ErrorActionPreference = "Stop"
$py = "$PSScriptRoot\.venv-round6\Scripts\python.exe"
$env:PYTHONWARNINGS = "ignore"
$env:PYTHONIOENCODING = "utf-8"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
Add-Type -Name P -Namespace K -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[K.P]::SetThreadExecutionState([uint32]2147483651) | Out-Null
$voice = "$env:DATA_ROOT\neurotrace\voice_audit\scripts"
$logs = "$PSScriptRoot\results_cv\paper"

function Invoke-Step([string]$dir, [string]$log, [string[]]$pyArgs) {
    Push-Location $dir
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"   # PS 5.1 turns native stderr (e.g. transformers warnings) into errors
    try {
        & $py -u @pyArgs 2>&1 | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 "$logs\$log"
        $ErrorActionPreference = $old
        if ($LASTEXITCODE -ne 0) { throw "$($pyArgs -join ' ') failed (exit $LASTEXITCODE); see $logs\$log" }
    } finally { Pop-Location }
}

if ($Part -in @("voice", "all")) {
    Invoke-Step $voice "round10_voice.log" @("paper_round10_voice.py", "perm", "kcl_reading")
    Invoke-Step $voice "round10_voice.log" @("paper_round10_voice.py", "lc")
    Invoke-Step $voice "round10_voice.log" @("paper_round10_voice.py", "perm", "kcl_reading_dialogue")
}
if ($Part -in @("hw_zham", "all")) {
    Invoke-Step $PSScriptRoot "round10_hw_zham.log" @("paper_round10_hw.py", "perm", "zham_fusion")
}
if ($Part -in @("hw_meander", "all")) {
    Invoke-Step $PSScriptRoot "round10_hw_meander.log" @("paper_round10_hw.py", "lc")
    Invoke-Step $PSScriptRoot "round10_hw_meander.log" @("paper_round10_hw.py", "perm", "handpd_meander")
}
if ($Part -in @("robust", "all")) {
    Invoke-Step $voice "round10_robust.log" @("r10b_robust.py")
}
if ($Part -in @("normalized", "all")) {
    Invoke-Step $voice "round10_normalized.log" @("r10_normalized.py")
}
if ($Part -in @("report", "all")) {
    Invoke-Step $PSScriptRoot "round10_report.log" @("paper_round10_report.py")
}
Write-Host "Round 10 part '$Part' finished"
