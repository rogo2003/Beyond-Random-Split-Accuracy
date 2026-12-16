"""Merge one source dataset's tau=8 analysis outputs into the shared audits/tau8/ files.

The transfer, robustness, background-shortcut and lesion-localization tools write fixed file
names, so running them for one dataset would overwrite the rows of the datasets already done.
Each dataset is therefore run into audits/tau8/by_source/<ds>/<tool>/ and merged here: the
shared file keeps every other dataset's rows and gets this dataset's rows (replacing any old
ones). The shared files are backed up first. Per-dataset files (prediction .npz, example
images) are copied. Afterwards rerun tools/transfer_errors.py on audits/tau8/external.

Usage: python tools/merge_tau8_by_source.py --dataset tealeafbd
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

R8 = Path(__file__).resolve().parents[1] / "audits" / "tau8"

# shared file (relative to audits/tau8) -> column holding the source dataset
TABLES = {
    "external/transfer_results.csv": "source",
    "external/transfer_comparisons.csv": "source",
    "robustness/robustness_per_condition.csv": "dataset",
    "robustness/robustness_summary.csv": "dataset",
    "robustness/robustness_paired_bootstrap.csv": "dataset",
    "background_shortcut/background_shortcut_results.csv": "dataset",
    "background_shortcut/background_shortcut_per_image.csv": "dataset",
    "lesion_localization/lesion_localization_records.csv": "source",
    "lesion_localization/lesion_localization_summary.csv": "source",
}
# per-dataset files to copy as they are: (subfolder, glob)
COPIES = [
    ("external/predictions", "{ds}__*.npz"),
    ("robustness", "predictions_{ds}.npz"),
    ("robustness", "example_{ds}_*.jpg"),
    ("background_shortcut", "example_{ds}_*.jpg"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()
    ds = args.dataset
    src = R8 / "by_source" / ds
    if not src.is_dir():
        raise SystemExit(f"Nothing to merge: {src} does not exist")

    backup = R8 / f"_backup_before_merge_{ds}_{datetime.now():%Y%m%d_%H%M%S}"
    for rel, col in TABLES.items():
        new_path = src / rel
        if not new_path.exists():
            raise SystemExit(f"Missing {new_path}; run the {rel.split('/')[0]} step for {ds} first")
        new = pd.read_csv(new_path)
        if set(new[col].unique()) != {ds}:
            raise SystemExit(f"{new_path} holds rows for {sorted(new[col].unique())}, expected only {ds}")
        shared_path = R8 / rel
        if shared_path.exists():
            (backup / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(shared_path, backup / rel)
            old = pd.read_csv(shared_path)
            kept = old[old[col] != ds]
            merged = pd.concat([kept, new], ignore_index=True)
        else:
            kept, merged = new.iloc[0:0], new
        shared_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(shared_path, index=False)
        print(f"{rel}: kept {len(kept)} rows of other datasets + {len(new)} rows of {ds}")

    excl_path, new_excl_path = R8 / "external" / "transfer_exclusions.json", src / "external" / "transfer_exclusions.json"
    if new_excl_path.exists():
        excl = json.loads(excl_path.read_text(encoding="utf-8")) if excl_path.exists() else {}
        if excl_path.exists():
            shutil.copy2(excl_path, backup / "external" / "transfer_exclusions.json")
        excl = {k: v for k, v in excl.items() if not k.startswith(f"{ds}->")}
        excl.update(json.loads(new_excl_path.read_text(encoding="utf-8")))
        excl_path.write_text(json.dumps(excl, indent=2), encoding="utf-8")

    for sub, pattern in COPIES:
        files = sorted((src / sub).glob(pattern.format(ds=ds)))
        (R8 / sub).mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, R8 / sub / f.name)
        print(f"{sub}/{pattern.format(ds=ds)}: copied {len(files)} files")
    print(f"Backup of the shared files before the merge: {backup}")


if __name__ == "__main__":
    main()
