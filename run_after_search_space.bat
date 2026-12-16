@echo off
rem Run AFTER run_complete_search_space.bat has finished in all three windows (each shows ALL DONE).
rem 1) Search-algorithm comparison (minutes, no training): replay check, all algorithms, statistics.
rem 2) Reference models (about 3-4 h of GPU): feature extraction, linear probes, transfer, corruptions.
rem Output: audits\tau8\search_algorithms\ and audits\tau8\reference_models\ ; log: after_search_space.log
cd /d "%~dp0"
set LOG=after_search_space.log
echo [%date% %time%] start > %LOG%
.venv\Scripts\python.exe tools\replay_search_algorithms.py validate >> %LOG% 2>&1 || goto :fail
.venv\Scripts\python.exe tools\replay_search_algorithms.py run      >> %LOG% 2>&1 || goto :fail
.venv\Scripts\python.exe tools\replay_search_algorithms.py stats    >> %LOG% 2>&1 || goto :fail
echo [%date% %time%] search comparison done >> %LOG%
.venv\Scripts\python.exe tools\reference_models.py features         >> %LOG% 2>&1 || goto :fail
.venv\Scripts\python.exe tools\reference_models.py evaluate         >> %LOG% 2>&1 || goto :fail
echo [%date% %time%] ALL DONE >> %LOG%
echo ALL DONE - see %LOG%
goto :eof
:fail
echo [%date% %time%] FAILED - see the lines above >> %LOG%
echo FAILED - see %LOG%
