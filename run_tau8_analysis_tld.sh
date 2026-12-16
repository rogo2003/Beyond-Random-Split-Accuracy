#!/usr/bin/env bash
# tau=8 analyses for Tea_Leaf_Disease (TLD) as source, run one step at a time so they
# do not compete with the running pipeline for memory. Outputs: audits/tau8/. Logs: audits/tau8/logs/.
set -u
cd "$(dirname "$0")"
P=.venv/Scripts/python.exe
O=audits/tau8
L=$O/logs
mkdir -p "$L"
DS=tea_leaf_disease
SEL=runs/$DS/selection/selection.json
MAN=data/manifests/$DS.csv
step() { echo "[$(date '+%F %H:%M')] $1" >> "$L/progress.log"; }
run() {  # run <name> <command...>: stop the whole batch on the first failure
  local name=$1; shift
  step "START $name"
  if "$@" > "$L/$name.log" 2>&1; then step "DONE  $name"; else step "FAILED $name (see $L/$name.log)"; exit 1; fi
}

run 1_leaf_masks       $P tools/leaf_masks.py --datasets $DS --output-dir $O/xai_masks
run 2_transfer         $P external_test.py evaluate --sources $DS --externals tea_sickness_kenya tealeafdiseasebd --hamming 8 --output-dir $O/external
run 3_transfer_errors  $P tools/transfer_errors.py --input-dir $O/external
run 4_background       $P tools/background_shortcut.py --datasets $DS --mask-dir $O/xai_masks --output-dir $O/background_shortcut
run 5_robustness       $P tools/robustness_eval.py --datasets $DS --save-examples --output-dir $O/robustness
run 6_lesion           $P tools/lesion_localization.py --sources $DS --output-dir $O/lesion_localization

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

# Edge export of the selected checkpoint (LiteRT in WSL); the phone benchmark follows separately.
CK=$($P -c "import json; print(json.load(open('$SEL'))['selected_checkpoint'])" | tr -d '\r')
run 8_edge_export      $P export_edge_litert.py --checkpoint "$CK" --manifest $MAN
step "ALL DONE"
