# NeuroTrace Round 7: rerun both parts (PART V7 voice, then PART H7 handwriting). Requires the Round 6
# checkpoints (run run_all_round6.ps1 first on a fresh machine). Every step resumes from its checkpoints;
# the report scripts refuse to overwrite finished round7_* result files.
# Environment: .venv-round6 plus praat-parselmouth, opensmile, transformers (requirements-round7.txt).
# V-D and H7.3 use the NVIDIA GPU through torch when available (CPU otherwise; slower, same method).
$ErrorActionPreference = "Stop"
$py = "$PSScriptRoot\.venv-round6\Scripts\python.exe"
$env:PYTHONWARNINGS = "ignore"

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

Write-Host "=== PART V7 (voice) ==="
$voice = "$env:DATA_ROOT\neurotrace\voice_audit\scripts"
Invoke-Step $voice @("r7_app_verify.py")                 # fixed app.py vs Round 6 cached features
Invoke-Step $voice @("r7_features.py")                   # 1 s windows: V-A, V-B (Praat), V-C (eGeMAPS)
Invoke-Step $voice @("r7_ssl.py")                        # V-D wav2vec2 / WavLM embeddings (GPU)
Invoke-Step $voice @("r7_select.py", "fourclass_vowels", "ahh_pd_vs_hc", "vowels_pd_vs_hc", "text_pd_vs_hc",
                     "dialogue_pd_vs_hc")                # nested selection, one checkpoint per outer fold
Invoke-Step $voice @("r7_summarize.py")

Write-Host "=== PART H7 (handwriting) ==="
Invoke-Step $PSScriptRoot @("r7h_run.py", "all")         # H7.1 QC, H7.2 (only if QC passes), H7.3
Invoke-Step $PSScriptRoot @("r7h_report.py")
