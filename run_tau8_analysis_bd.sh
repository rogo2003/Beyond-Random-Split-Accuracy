#!/usr/bin/env bash
# tau=8 analyses for TeaLeafBD (BD) as source; same steps as run_tau8_analysis_tld.sh plus the
# Adebayo sanity checks. Runs alongside the SL pipeline, one step at a time.
# Tools that write fixed file names (transfer, background, robustness, lesion) write to
# audits/tau8/by_source/$DS/ and are merged into the shared audits/tau8/ files (backup first),
# so the TLD rows are kept. Logs: audits/tau8/logs/ (progress.log is shared with TLD).
set -u
cd "$(dirname "$0")"
P=.venv/Scripts/python.exe
O=audits/tau8
L=$O/logs
DS=tealeafbd
B=$O/by_source/$DS
mkdir -p "$L" "$B"
SEL=runs/$DS/selection/selection.json
MAN=data/manifests/$DS.csv
step() { echo "[$(date '+%F %H:%M')] [$DS] $1" >> "$L/progress.log"; }
run() {  # run <name> <command...>: stop the whole batch on the first failure
  local name=$1; shift
  step "START $name"
  if "$@" > "$L/${DS}_$name.log" 2>&1; then step "DONE  $name"; else step "FAILED $name (see $L/${DS}_$name.log)"; exit 1; fi
}

run 1_leaf_masks       $P tools/leaf_masks.py --datasets $DS --output-dir $O/xai_masks
run 2_transfer         $P external_test.py evaluate --sources $DS --externals tea_sickness_kenya tealeafdiseasebd --hamming 8 --output-dir $B/external
run 4_background       $P tools/background_shortcut.py --datasets $DS --mask-dir $O/xai_masks --output-dir $B/background_shortcut
run 5_robustness       $P tools/robustness_eval.py --datasets $DS --save-examples --geometry per_resolution --output-dir $B/robustness
run 6_lesion           $P tools/lesion_localization.py --sources $DS --output-dir $B/lesion_localization
run 6b_merge           $P tools/merge_tau8_by_source.py --dataset $DS
run 3_transfer_errors  $P tools/transfer_errors.py --input-dir $O/external

# XAI: selected model and the locked checkpoint of every baseline, on the same images.
MASKS=$O/xai_masks/$DS/mask_manifest.csv
run 7_xai_selected     $P xai.py --selection $SEL --manifest $MAN --mask-manifest $MASKS --samples-per-class 20 --same-images --output-dir $O/xai/$DS/selected
for ck in $($P -c "
import json, glob
from pathlib import Path
for f in sorted(glob.glob('runs/$DS/test_evaluation/baseline__*/seed_*/test_metrics.json')):
    print(Path(json.load(open(f))['checkpoint']).as_posix().replace(' ', '%20'))"); do
  ck=${ck%$'\r'}; ck=${ck//%20/ }
  name=$(basename "$(dirname "$ck")")
  run "7_xai_$name" $P xai.py --selection $SEL --manifest $MAN --mask-manifest $MASKS --samples-per-class 20 --same-images --checkpoint "$ck" --output-dir $O/xai/$DS/$name
done

# Adebayo et al. (2018) sanity checks: default (model + ImageNet-init data), scratch data, lesion control.
run 9a_sanity          $P tools/sanity_checks.py --dataset $DS
run 9b_sanity_scratch  $P tools/sanity_checks.py --dataset $DS --test data --init scratch --max-epochs 300
run 9c_sanity_lesion   $P tools/sanity_checks.py --dataset $DS --test lesion

# Edge export of the selected checkpoint (LiteRT in WSL); the phone benchmark follows separately.
CK=$($P -c "import json; print(json.load(open('$SEL'))['selected_checkpoint'])" | tr -d '\r')
run 8_edge_export      $P export_edge_litert.py --checkpoint "$CK" --manifest $MAN
step "ALL DONE"
