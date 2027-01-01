Set-Location $PSScriptRoot
& (Join-Path $PSScriptRoot "venv\Scripts\Activate.ps1")

Write-Host "=== RTMPose 133pt Batch Extraction (Resume Enabled) ===" -ForegroundColor Cyan
Write-Host "Using venv Python: $((Get-Command python).Source)" -ForegroundColor DarkGray

& (Join-Path $PSScriptRoot "venv\Scripts\python.exe") "src\modules\batch_rtmpose_pipeline.py" `
  --exclude syn `
  --delete-zip `
  --max-failed-to-keep 10 `
  --rtm-mode balanced `
  --device cuda `
  --workers 3 `
  --det-interval 5 `
  --build-cache `
  --classes 200 `
  --min-samples 2

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n[v] Batch extraction & cache build finished!" -ForegroundColor Green
    Write-Host "Next steps:" -ForegroundColor Yellow
    Write-Host "  python src\modules\word_extractor.py train --rtmpose"
    Write-Host "  python src\modules\word_extractor.py eval --rtmpose"
} else {
    Write-Host "`n[!] Process exited with code $LASTEXITCODE" -ForegroundColor Red
}
