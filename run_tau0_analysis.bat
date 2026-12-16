@echo off
REM tau=0 "before" analyses on the finished tau=0 runs (locked models only, no training).
REM Reads runs\ and data\manifests\ (still the tau=0 versions). Writes only under audits\tau0\.
REM Do NOT rebuild the manifests or move runs\ until this has finished.
REM Each step logs to audits\tau0\logs\<step>.log; the batch stops at the first failure.

cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
set OUT=audits\tau0
if not exist %OUT%\logs mkdir %OUT%\logs
echo [%date% %time%] tau0 analysis started > %OUT%\logs\progress.log

echo [1/5] Transfer evaluation: 3 sources x (2 other study datasets + 2 external)
%PY% external_test.py evaluate --sources tealeafbd tea_leaf_disease sri_lankan --externals tea_sickness_kenya tealeafdiseasebd --hamming 8 --output-dir %OUT%\external > %OUT%\logs\1_external.log 2>&1
if errorlevel 1 goto fail
echo [%date% %time%] 1 transfer done >> %OUT%\logs\progress.log

echo [2/5] Per-class transfer errors
%PY% tools\transfer_errors.py --input-dir %OUT%\external > %OUT%\logs\2_transfer_errors.log 2>&1
if errorlevel 1 goto fail
echo [%date% %time%] 2 transfer errors done >> %OUT%\logs\progress.log

echo [3/5] Leaf masks for the test images
%PY% tools\leaf_masks.py --datasets tealeafbd tea_leaf_disease sri_lankan --output-dir %OUT%\xai_masks > %OUT%\logs\3_leaf_masks.log 2>&1
if errorlevel 1 goto fail
echo [%date% %time%] 3 leaf masks done >> %OUT%\logs\progress.log

echo [4/5] Background shortcut test
%PY% tools\background_shortcut.py --datasets tealeafbd tea_leaf_disease sri_lankan --mask-dir %OUT%\xai_masks --output-dir %OUT%\background_shortcut > %OUT%\logs\4_background.log 2>&1
if errorlevel 1 goto fail
echo [%date% %time%] 4 background shortcut done >> %OUT%\logs\progress.log

echo [5/5] Robustness to field-capture corruptions (longest step)
%PY% tools\robustness_eval.py --datasets tealeafbd tea_leaf_disease sri_lankan --save-examples --output-dir %OUT%\robustness > %OUT%\logs\5_robustness.log 2>&1
if errorlevel 1 goto fail
echo [%date% %time%] 5 robustness done - ALL DONE >> %OUT%\logs\progress.log
echo ALL DONE. Results are in %OUT%\
goto end

:fail
echo [%date% %time%] FAILED - see the last log in %OUT%\logs >> %OUT%\logs\progress.log
echo FAILED. See the last log in %OUT%\logs\

:end
