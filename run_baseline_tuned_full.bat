@echo off
rem Baseline-tuning sensitivity, step 3: full 5-seed training (seeds 0-4, FINAL protocol) of the proxy-best settings
rem whose proxy gain clearly exceeded seed noise (19 Nov 2026):
rem   tea_leaf_disease  mobilenet_v2   224 px, dropout 0.1
rem   tea_leaf_disease  resnet18       224 px, dropout 0.0
rem   tealeafbd         mobilevit_xxs  192 px, dropout 0.1
rem Every model is saved (checkpoint + validation logits) under audits\tau8\baseline_tuning\full_runs\<dataset>\.
rem runs\ is not touched. Restartable: train_final.py skips seeds whose checkpoint already exists.
cd /d "%~dp0"
set OUT=audits\tau8\baseline_tuning\full_runs
set LOG=%OUT%\runner.log
if not exist "%OUT%" mkdir "%OUT%"
echo [%date% %time%] runner started >> "%LOG%"

call :train tea_leaf_disease mobilenet_v2 224 0.1 || exit /b 1
call :train tea_leaf_disease resnet18 224 0.0 || exit /b 1
call :train tealeafbd mobilevit_xxs 192 0.1 || exit /b 1

echo [%date% %time%] ALL RUNS DONE >> "%LOG%"
exit /b 0

:train
echo [%date% %time%] starting %1 %2 r%3 d%4 >> "%LOG%"
".venv\Scripts\python.exe" baselines.py --manifest data\manifests\%1.csv --backbone %2 --resolution %3 --dropout %4 --seeds 0 1 2 3 4 --output-root %OUT%\%1 >> "%OUT%\stdout_%1_%2.log" 2>&1
if errorlevel 1 (
    echo [%date% %time%] STOPPED on %1 %2, see stdout_%1_%2.log >> "%LOG%"
    exit /b 1
)
echo [%date% %time%] finished %1 %2 r%3 d%4 >> "%LOG%"
exit /b 0
