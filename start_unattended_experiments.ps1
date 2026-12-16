Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  STARTING UNATTENDED TEA LEAF EXPERIMENT PIPELINE" -ForegroundColor Green
Write-Host "  Timestamp: $(Get-Date)" -ForegroundColor Gray
Write-Host "======================================================================" -ForegroundColor Cyan

python run_pipeline_unattended.py $args

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  PIPELINE FINISHED. Status saved to pipeline_status.json" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan
