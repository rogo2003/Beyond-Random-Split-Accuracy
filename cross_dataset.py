"""Build explicit aligned-class source-to-target manifests.

Taxonomy alignment is never inferred. A human-reviewed JSON map must specify a
canonical label or null for every source/target class. The resulting protocol
uses source train/validation and raw target test only. Cross-dataset exact and
near duplicates are removed from the target test and reported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA
from data import BKTree, hamming64, load_manifest, sha256_file, verify_split_integrity


def _load_map(path: Path) -> dict:
    mapping = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict):
        raise ValueError("Taxonomy map must be a JSON object keyed by dataset_key")
    return mapping


def build_cross_domain_manifest(
    source_manifest: Path,
    target_manifest: Path,
    taxonomy_map: Path,
    output: Path,
    hamming_threshold: int = DATA.near_duplicate_hamming,
) -> tuple[Path, Path]:
    source = load_manifest(source_manifest)
    target = load_manifest(target_manifest)
    verify_split_integrity(source)
    verify_split_integrity(target)
    mapping = _load_map(taxonomy_map)
    source_key = source["dataset_key"].unique().tolist()
    target_key = target["dataset_key"].unique().tolist()
    if len(source_key) != 1 or len(target_key) != 1:
        raise ValueError("Each input manifest must contain exactly one dataset_key")
    source_key, target_key = source_key[0], target_key[0]
    if source_key not in mapping or target_key not in mapping:
        raise ValueError(f"Taxonomy map must contain {source_key!r} and {target_key!r}")

    for frame, key in ((source, source_key), (target, target_key)):
        observed = set(frame["label"].unique())
        missing = observed - set(mapping[key])
        if missing:
            raise ValueError(f"Taxonomy map for {key} is missing labels: {sorted(missing)}")
        frame["canonical_label"] = frame["label"].map(mapping[key])

    source_rows = source[
        source["include"] & source["split"].isin(["train", "val"]) & source["canonical_label"].notna()
    ].copy()
    target_rows = target[
        target["include"] & (target["split"] == "test") & (~target["is_augmented"]) & target["canonical_label"].notna()
    ].copy()
    common = sorted(set(source_rows["canonical_label"]) & set(target_rows["canonical_label"]))
    source_rows = source_rows[source_rows["canonical_label"].isin(common)]
    target_rows = target_rows[target_rows["canonical_label"].isin(common)]
    if len(common) < 2:
        raise ValueError(f"Only {len(common)} aligned classes remain: {common}")

    source_hashes = set(source_rows["sha256"])
    tree = BKTree()
    source_index = source_rows.reset_index(drop=True)
    for index, row in source_index.iterrows():
        tree.add(int(row["dhash64"]), index)
    exclusions = []
    keep = []
    for index, row in target_rows.iterrows():
        reasons = []
        if row["sha256"] in source_hashes:
            reasons.append("exact_cross_dataset_duplicate")
        near_matches = tree.query(int(row["dhash64"]), hamming_threshold)
        if near_matches:
            reasons.append("near_cross_dataset_duplicate")
        if reasons:
            exclusions.append({
                "sample_id": row["sample_id"], "reasons": reasons,
                "near_source_sample_ids": source_index.iloc[near_matches]["sample_id"].tolist(),
            })
        else:
            keep.append(index)
    target_rows = target_rows.loc[keep].copy()

    # The `len(common) < 2` guard above ran before duplicate exclusion, so it
    # cannot catch a class whose target-test images were all excluded as
    # source/target duplicates. A class with zero test rows would otherwise
    # silently produce undefined precision/recall for that class and skew the
    # macro-averaged metrics, instead of failing loudly like the rest of this
    # leakage-controlled pipeline does.
    unsupported_classes = sorted(set(common) - set(target_rows["canonical_label"]))
    if unsupported_classes:
        raise ValueError(
            f"Class(es) {unsupported_classes} have zero target-test rows remaining "
            "after excluding source/target duplicates; cross-domain evaluation cannot "
            "compute a meaningful metric for a class with no test support. Review the "
            "taxonomy map or duplicate exclusions for these classes."
        )

    combined = pd.concat([source_rows, target_rows], ignore_index=True)
    combined["label"] = combined["canonical_label"]
    class_to_idx = {label: index for index, label in enumerate(common)}
    combined["label_idx"] = combined["label"].map(class_to_idx).astype(int)
    combined["dataset_key"] = f"{source_key}_to_{target_key}"
    combined["include"] = True
    combined["excluded_reason"] = ""
    # Source split remains train/val; target remains test.
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.drop(columns=["canonical_label"]).to_csv(output, index=False)
    summary = {
        "source_manifest": str(source_manifest), "target_manifest": str(target_manifest),
        "taxonomy_map": str(taxonomy_map), "source_dataset": source_key, "target_dataset": target_key,
        "canonical_classes": common, "class_to_idx": class_to_idx,
        "source_train_n": int((combined["split"] == "train").sum()),
        "source_val_n": int((combined["split"] == "val").sum()),
        "target_test_n": int((combined["split"] == "test").sum()),
        "target_duplicate_exclusions": exclusions,
        "manifest_sha256": sha256_file(output),
    }
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output, summary_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--target-manifest", required=True, type=Path)
    parser.add_argument("--taxonomy-map", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hamming-threshold", type=int, default=DATA.near_duplicate_hamming)
    args = parser.parse_args()
    print(build_cross_domain_manifest(
        args.source_manifest, args.target_manifest, args.taxonomy_map,
        args.output, args.hamming_threshold,
    ))


if __name__ == "__main__":
    main()
