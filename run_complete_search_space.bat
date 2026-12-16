@echo off
rem Complete the configuration space for all three datasets (one window per dataset, run in parallel).
rem Each window shows progress and an estimate of the time left; logs: runs\<dataset>\search\exhaustive\progress.log
rem Safe to close and restart: finished evaluations are kept in the cache and skipped.
cd /d "%~dp0"
start "Search space: TLD" cmd /k .venv\Scripts\python.exe tools\complete_search_space.py --dataset tea_leaf_disease
start "Search space: BD"  cmd /k .venv\Scripts\python.exe tools\complete_search_space.py --dataset tealeafbd
start "Search space: SL"  cmd /k .venv\Scripts\python.exe tools\complete_search_space.py --dataset sri_lankan
