# NeuroTrace Round 8 + paper evidence package. Requires the Round 7 checkpoints (run run_all_round7.ps1 first on a
# fresh machine). Every step resumes from its checkpoints; report scripts refuse to overwrite finished outputs.
# Keeps the laptop awake while running (Modern Standby laptops pause work when the display turns off).
$ErrorActionPreference = "Stop"
$py = "$PSScriptRoot\.venv-round6\Scripts\python.exe"
$env:PYTHONWARNINGS = "ignore"
Add-Type -Name P -Namespace K -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[K.P]::SetThreadExecutionState([uint32]2147483651) | Out-Null

function Invoke-Step($dir, [string[]]$step) {
    Push-Location $dir
    try {
        Write-Host "--- $($step -join ' ') ---"
        & $py -u @step
        if ($LASTEXITCODE -ne 0) { throw "$($step -join ' ') failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
}

Write-Host "=== PART H8 (handwriting) ==="
Invoke-Step $PSScriptRoot @("r8h_run.py")             # H8.1 Zham fusion, H8.2 nested threshold
Invoke-Step $PSScriptRoot @("r8h_report.py")

Write-Host "=== PART V8 (voice) ==="
Invoke-Step "$env:DATA_ROOT\neurotrace\voice_audit\scripts" @("r8_voice.py")

Write-Host "=== Paper evidence ==="
Invoke-Step $PSScriptRoot @("paper_evidence.py")      # ROC, calibration, decision curves, master table
Invoke-Step $PSScriptRoot @("paper_permutation.py")   # label-permutation tests, handwriting (slow)
Invoke-Step "$env:DATA_ROOT\neurotrace\voice_audit\scripts" @("paper_permutation_voice.py")  # voice tests
Invoke-Step $PSScriptRoot @("paper_figures2.py")      # permutation, ROC-band, confusion, Grad-CAM figures
