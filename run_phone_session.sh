#!/usr/bin/env bash
# One-session on-device benchmark of every deployed model (and all variants of the selected models), in
# interleaved order, two rounds (second in reverse order); 1- and 2-thread runs pinned to the Cortex-A76
# cores (taskset c0 = cpu6-7), 4 threads unpinned. Order: $S/order.txt (tools/phone_session.py order).
# The phone is kept awake for the whole session (svc power stayon usb): on 13 Oct the screen-off Doze state
# slowed the last runs by 13-35 %. Session folder: S=runs/export/android_session_<date>[_tag] (default 13 Oct).
set -u
cd "$(dirname "$0")"
export PATH="$(cd ../../platform-tools && pwd):$PATH"
export MSYS_NO_PATHCONV=1
P=.venv/Scripts/python.exe
S=${S:-runs/export/android_session_2026-10-13}
L=$S/session.log
mapfile -t LINES < $S/order.txt
adb shell svc power stayon usb; adb shell input keyevent KEYCODE_WAKEUP
trap 'adb shell svc power stayon false' EXIT
echo "[$(date '+%F %H:%M')] start, ${#LINES[@]} runs" >> $L
for line in "${LINES[@]}"; do
  read -r rnd mid path <<< "${line%$'\r'}"
  [ -f "$S/$rnd/$mid/android_benchmark.json" ] && continue
  adb shell input keyevent KEYCODE_WAKEUP
  echo "[$(date '+%F %H:%M:%S')] $rnd $mid $(adb shell dumpsys battery | grep -E '  level|temperature' | tr -s ' ' | tr '\n' ' ')" >> $L
  if ! $P benchmark_android.py --tflite "$path" --model-id "$mid" --pin-mask c0 \
       --benchmark-binary tools/android/litert_android_arm64_benchmark_model \
       --output-dir $S/$rnd --results-csv $S/session_results.csv < /dev/null >> $S/benchmark_output.log 2>&1; then
    echo "FAILED $rnd $mid" >> $L; exit 1
  fi
  sleep 20
done
$P tools/phone_session.py summary --session $S >> $L 2>&1
echo "[$(date '+%F %H:%M')] ALL DONE" >> $L
