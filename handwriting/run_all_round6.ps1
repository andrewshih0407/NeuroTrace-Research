# NeuroTrace Round 6: rerun both parts from raw data (PART V voice, then PART H handwriting).
# Every step resumes from its checkpoints; the report scripts refuse to overwrite finished result files,
# so move round6_* results aside first if you want them regenerated.
# Environment: .venv-round6 (requirements-round6.txt; Python 3.11.9, scikit-learn 1.8.0 - fold assignment
# depends on the scikit-learn version).
$ErrorActionPreference = "Stop"
$py = "$PSScriptRoot\.venv-round6\Scripts\python.exe"
$env:PYTHONWARNINGS = "ignore"

Write-Host "=== PART V (voice) ==="
& "$env:DATA_ROOT\neurotrace\voice_audit\run_round6_voice.ps1"

Write-Host "=== PART H (handwriting) ==="
Push-Location $PSScriptRoot
try {
    # H3 reproduction gate first (aborts everything if Round 5 does not reproduce), then H1, H2,
    # the H3 external check (uses H1), H4, figures, report.
    $steps = @(
        @("r6_h3_strokes.py", "gate"), @("r6_h1_phash.py"), @("r6_h2_background.py"),
        @("r6_h3_strokes.py", "external"), @("r6_h4_attribution.py"), @("r6_figures.py"), @("round6_report.py"))
    foreach ($s in $steps) {
        Write-Host "--- $($s -join ' ') ---"
        & $py -u @s
        if ($LASTEXITCODE -ne 0) { throw "$($s -join ' ') failed with exit code $LASTEXITCODE" }
    }
} finally {
    Pop-Location
}
