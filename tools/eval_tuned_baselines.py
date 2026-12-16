"""Baseline-tuning sensitivity, step 4: test evaluation of the tuned baselines.

Reviewer points 3 and 8. The tuned baselines (5 seeds each, trained by
run_baseline_tuned_full.bat into audits/tau8/baseline_tuning/full_runs/) are evaluated
on the locked tau=8 test split with the same function as the original baselines
(evaluate_final.evaluate_checkpoint: temperature fitted on validation, bootstrap CIs).
All 5 seeds are evaluated; the "locked" tuned checkpoint is chosen exactly as for the
original baselines (evaluate_baselines.py): highest validation macro-F1, then lowest
validation ECE, then lowest seed.

It then builds a mirror runs root (audits/tau8/baseline_tuning/stats_root/<ds>/) whose
test_evaluation/ holds the selected model and the 7 baselines, with each tuned baseline
REPLACING its untuned original (so the family stays at 7 comparisons), and runs
tools/group_aware_stats.py on it (--no-robustness). runs/ is only read.

Output: audits/tau8/baseline_tuning/test_evaluation/<ds>/<model_id>/seed_<k>/,
        audits/tau8/baseline_tuning/stats_root/, audits/tau8/baseline_tuning/group_aware/,
        audits/tau8/baseline_tuning/tuned_test_summary.csv
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_final import evaluate_checkpoint  # noqa: E402

BT = ROOT / "audits" / "tau8" / "baseline_tuning"
FULL = BT / "full_runs"
EVAL = BT / "test_evaluation"
MIRROR = BT / "stats_root"
TUNED = {  # dataset -> {tuned model dir: untuned original model id}
    "tea_leaf_disease": {"baseline__mobilenet_v2_r224_d0.1": "baseline__mobilenet_v2_r224_d0.2",
                         "baseline__resnet18_r224_d0.0": "baseline__resnet18_r224_d0.2"},
    "tealeafbd": {"baseline__mobilevit_xxs_r192_d0.1": "baseline__mobilevit_xxs_r224_d0.2"},
}


def main() -> None:
    rows = []
    for ds, models in TUNED.items():
        manifest = ROOT / "data" / "manifests" / f"{ds}.csv"
        selection = ROOT / "runs" / ds / "selection" / "selection.json"
        for mdir in models:
            runs = json.loads((FULL / ds / mdir / "all_seeds.json").read_text(encoding="utf-8"))
            locked = sorted(runs, key=lambda r: (-r["val_metrics"]["macro_f1"], r["val_metrics"]["ece"], r["seed"]))[0]
            for r in runs:
                ckpt = FULL / ds / mdir / f"seed_{r['seed']}.pt"  # recorded paths may be relative
                res = evaluate_checkpoint(ckpt, manifest, EVAL / ds, FULL / ds / mdir / f"seed_{r['seed']}_validation.npz",
                                          selection, 5000)
                rows.append({"dataset": ds, "model_id": res["model_id"], "seed": res["seed"],
                             "locked": r["seed"] == locked["seed"],
                             "val_macro_f1": r["val_metrics"]["macro_f1"], "val_ece": r["val_metrics"]["ece"],
                             "test_macro_f1": res["raw_metrics"]["macro_f1"],
                             "test_accuracy": res["raw_metrics"]["accuracy"]})
                print(rows[-1], flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(BT / "tuned_test_summary.csv", index=False)

    # mirror runs root: selected + 7 baselines, tuned replacing untuned
    if MIRROR.exists():
        shutil.rmtree(MIRROR)
    for ds, models in TUNED.items():
        src, dst = ROOT / "runs" / ds, MIRROR / ds
        shutil.copytree(src / "selection", dst / "selection")
        replaced = set(models.values())
        for d in (src / "test_evaluation").iterdir():
            if d.name not in replaced:
                shutil.copytree(d, dst / "test_evaluation" / d.name)
        for mdir in models:
            seed = int(summary[(summary.dataset == ds) & (summary.model_id == mdir) & summary.locked].seed.iloc[0])
            shutil.copytree(EVAL / ds / mdir / f"seed_{seed}", dst / "test_evaluation" / mdir / f"seed_{seed}")
    subprocess.run([sys.executable, str(ROOT / "tools" / "group_aware_stats.py"), "--datasets", *TUNED,
                    "--runs-root", str(MIRROR), "--output-dir", str(BT / "group_aware"), "--no-robustness"],
                   check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
