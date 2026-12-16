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

step "XAI RERUN DONE"
