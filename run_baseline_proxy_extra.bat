@echo off
rem Baseline-tuning sensitivity, step 2: proxy scores for ResNet-18, MobileNetV2 and MobileViT-XXS
rem (tools/baseline_proxy_extra.py), one dataset at a time (other processes hold most of the commit memory).
rem Restartable: finished evaluations are cached in audits\tau8\baseline_tuning\proxy_cache_<dataset>.jsonl.
cd /d "%~dp0"
set LOG=audits\tau8\baseline_tuning\runner.log
echo [%date% %time%] runner started >> "%LOG%"
for %%D in (tea_leaf_disease sri_lankan tealeafbd) do (
    echo [%date% %time%] starting %%D >> "%LOG%"
    ".venv\Scripts\python.exe" tools\baseline_proxy_extra.py --dataset %%D >> "audits\tau8\baseline_tuning\stdout_%%D.log" 2>&1
    if errorlevel 1 (
        echo [%date% %time%] STOPPED on %%D, see progress_%%D.log >> "%LOG%"
        exit /b 1
    )
)
echo [%date% %time%] ALL DATASETS DONE >> "%LOG%"
