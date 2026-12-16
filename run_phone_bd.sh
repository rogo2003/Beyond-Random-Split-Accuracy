#!/usr/bin/env bash
# On-device LiteRT benchmark of the BD tau=8 selected model (same protocol as TLD: INT8/FP16/FP32,
# XNNPACK, 1/2/4 threads, 5 warm-up + 50 runs x 10 repetitions). Log: audits/tau8/logs/tealeafbd_10_phone.log
set -u
cd "$(dirname "$0")"
export PATH="$(cd ../../platform-tools && pwd):$PATH"
export MSYS_NO_PATHCONV=1
P=.venv/Scripts/python.exe
SEL=runs/tealeafbd/selection/selection.json
read -r M S < <($P -c "import json; s=json.load(open('$SEL')); print(s['selected_model_id'], s['selected_seed'])" | tr -d '\r')
L=audits/tau8/logs
echo "[$(date '+%F %H:%M')] [tealeafbd] START 10_phone ($M seed $S)" >> $L/progress.log
adb shell dumpsys battery | grep -E "level|temperature|USB powered" >> $L/tealeafbd_10_phone.log
for v in int8 fp16 fp32; do
  if ! $P benchmark_android.py --tflite runs/export/$M/seed_$S/model_$v.tflite --model-id bd_tau8_${M}_s${S}_$v \
       --benchmark-binary tools/android/litert_android_arm64_benchmark_model >> $L/tealeafbd_10_phone.log 2>&1; then
    echo "[$(date '+%F %H:%M')] [tealeafbd] FAILED 10_phone $v" >> $L/progress.log; exit 1
  fi
done
echo "[$(date '+%F %H:%M')] [tealeafbd] DONE  10_phone" >> $L/progress.log
