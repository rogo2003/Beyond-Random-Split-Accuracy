@echo off
title Unattended Tea Leaf Publication Experiments
echo ======================================================================
echo   STARTING UNATTENDED TEA LEAF EXPERIMENT PIPELINE
echo   Time: %DATE% %TIME%
echo   Working Directory: %CD%
echo ======================================================================

python run_pipeline_unattended.py %*

echo.
echo ======================================================================
echo   PIPELINE FINISHED. Status saved to pipeline_status.json
echo ======================================================================
pause
