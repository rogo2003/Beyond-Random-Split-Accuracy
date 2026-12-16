"""Cross-dataset exact and near-duplicate audit for all intended datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from config import DATA
from data import BKTree, hamming64, load_manifest


def audit(manifests, output: Path, hamming_threshold: int = DATA.near_duplicate_hamming) -> dict:
    manifests = [Path(path) for path in manifests]
    missing = [str(path) for path in manifests if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot run the cross-dataset audit because these manifests do not exist: "
            + ", ".join(missing)
            + ". Manifest preparation may have failed; resolve its reported errors first."
        )
    frames = []
    for path in manifests:
        frame = load_manifest(path, verify_paths=False)
        frame = frame[frame["include"]].copy()
        frame["manifest"] = str(path)
        # pandas infers a numeric dtype (int64/uint64, or object if a value
        # exceeds uint64 -- dhash64 is now a 256-bit value) per-file
        # depending on that file's own value range. Concatenating frames
        # with mismatched dtypes can silently upcast the combined column to
        # float64, which loses precision on large hash values and corrupts
        # the exact hashes this audit compares. Force every frame's column
        # to plain Python ints (object dtype) so concatenation never has a
        # numeric dtype conflict to resolve, regardless of hash magnitude.
        frame["dhash64"] = frame["dhash64"].apply(int)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)

    exact = []
    for digest, group in combined.groupby("sha256"):
        if group["dataset_key"].nunique() > 1:
            exact.append({
                "sha256": digest,
                "dataset_keys": sorted(group["dataset_key"].unique()),
                "labels": sorted(group["label"].unique()),
                "sample_ids": group["sample_id"].tolist(),
                "paths": group["path"].tolist(),
            })

    near = []
    tree = BKTree()
    rows = combined.reset_index(drop=True)
    for index, row in rows.iterrows():
        value = int(row["dhash64"])
        for other_index in tree.query(value, hamming_threshold):
            other = rows.iloc[other_index]
            if other["dataset_key"] == row["dataset_key"]:
                continue
            if other["sha256"] == row["sha256"]:
                continue
            near.append({
                "hamming_distance": hamming64(value, int(other["dhash64"])),
                "sample_a": row["sample_id"], "dataset_a": row["dataset_key"], "label_a": row["label"],
                "sample_b": other["sample_id"], "dataset_b": other["dataset_key"], "label_b": other["label"],
                "path_a": row["path"], "path_b": other["path"],
            })
        tree.add(value, index)

    report = {
        "manifests": [str(path) for path in manifests],
        "n_images": int(len(combined)),
        "exact_cross_dataset_groups": exact,
        "near_cross_dataset_pairs": near,
        "near_duplicate_hamming_threshold": hamming_threshold,
        "safe_for_cross_dataset_evaluation": len(exact) == 0 and len(near) == 0,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", nargs="+", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=DATA.reports_dir / "cross_dataset_duplicates.json")
    parser.add_argument("--hamming-threshold", type=int, default=DATA.near_duplicate_hamming)
    args = parser.parse_args()
    report = audit(args.manifests, args.output, args.hamming_threshold)
    print(json.dumps({
        "n_images": report["n_images"],
        "exact_groups": len(report["exact_cross_dataset_groups"]),
        "near_pairs": len(report["near_cross_dataset_pairs"]),
        "safe_for_cross_dataset_evaluation": report["safe_for_cross_dataset_evaluation"],
    }, indent=2))


if __name__ == "__main__":
    main()
