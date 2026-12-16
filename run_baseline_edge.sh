#!/usr/bin/env bash
# Item 1 of the improvement plan: LiteRT export + on-device benchmark of the 7 locked baselines of
# each dataset, with the protocol used for the selected models (INT8/FP16/FP32, XNNPACK, 1/2/4 threads,
# 5 warm-up + 50 runs x 10 repetitions). Exports: runs/export/baselines/<ds>/<model>/seed_<s>/
# (per dataset, because baseline ids and seeds coincide across datasets). Logs: audits/tau8/logs/baseline_edge*.
set -u
cd "$(dirname "$0")"
export PATH="$(cd ../../platform-tools && pwd):$PATH"
export MSYS_NO_PATHCONV=1
P=.venv/Scripts/python.exe
L=audits/tau8/logs
DATASETS=${DATASETS:-"tea_leaf_disease tealeafbd"}
step() { echo "[$(date '+%F %H:%M')] [baseline_edge] $1" >> $L/progress.log; }
declare -A SHORT=([tea_leaf_disease]=tld [tealeafbd]=bd [sri_lankan]=sl)

ckpts() {  # <ds>: locked baseline checkpoints, one per line
  $P -c "
import json, glob
for f in sorted(glob.glob('runs/$1/test_evaluation/baseline__*/seed_*/test_metrics.json')):
    print(json.load(open(f))['checkpoint'])" | tr -d '\r'
}

# 1) exports (WSL, CPU only)
for ds in $DATASETS; do
  while IFS= read -r ck; do
    m=$(basename "$(dirname "$ck")"); s=$(basename "$ck" .pt)
    out=runs/export/baselines/$ds
    if [ -f "$out/$m/$s/conversion_parity.json" ] || [ -f "$out/${m#baseline__}/$s/conversion_parity.json" ]; then step "SKIP export $ds $m $s (exists)"; continue; fi
    step "START export $ds $m $s"
    if $P export_edge_litert.py --checkpoint "$ck" --manifest data/manifests/$ds.csv --output-dir $out < /dev/null > "$L/baseline_edge_export_${ds}_${m}.log" 2>&1; then
      step "DONE  export $ds $m $s"; else step "FAILED export $ds $m $s"; exit 1; fi
  done < <(ckpts $ds)
done

# 2) phone benchmark: wait (max 60 min) until the battery is above 90 %
for i in $(seq 1 60); do
  lvl=$(adb shell dumpsys battery | grep "  level:" | tr -dc '0-9'); [ "${lvl:-0}" -gt 90 ] && break; sleep 60
done
step "phone battery ${lvl}%"
for ds in $DATASETS; do
  for parity in $(find runs/export/baselines/$ds -name conversion_parity.json | sort); do
    dir=$(dirname "$parity"); s=$(basename "$dir"); m=$(basename "$(dirname "$dir")")
    adb shell dumpsys battery | grep -E "  level|temperature" | tr '\n' ' ' | sed "s/^/[$ds $m $s] /" >> $L/baseline_edge_phone.log; echo >> $L/baseline_edge_phone.log
    for v in int8 fp16 fp32; do
      id=bl_${SHORT[$ds]}_tau8_${m}_${s/seed_/s}_$v
      if [ -f runs/export/android/$id/android_benchmark.json ]; then continue; fi
      if ! $P benchmark_android.py --tflite $dir/model_$v.tflite --model-id $id \
           --benchmark-binary tools/android/litert_android_arm64_benchmark_model < /dev/null >> $L/baseline_edge_phone.log 2>&1; then
        step "FAILED phone $id"; exit 1; fi
    done
    step "DONE  phone $ds $m $s"
  done
done
step "ALL DONE"
