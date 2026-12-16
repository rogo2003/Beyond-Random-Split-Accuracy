"""Transfer evaluation of the locked models: cross-dataset and external test-only.

External datasets are never used for training, model selection, calibration or
tuning. The locked models of each source dataset (the selected model and the
validation-selected seed of every baseline) are evaluated unchanged.

``prepare``   Build a manifest in which every raw image of an external dataset
              is a test image. Offline augmentations are excluded; duplicate
              groups are recorded with the same hashing as the main pipeline.
``evaluate``  For every (source, target) pair, where targets are the test splits
              of the other study datasets and the external datasets, keep
              the canonical classes the two share (configs/taxonomy_map_external.json), remove external
              images that duplicate a source training or validation image
              (identical SHA-256, or dHash within tau), and evaluate each
              locked source model. Predictions are restricted to the shared
              classes by summing softmax probability within each canonical
              class. The same restriction on the source's own test split gives
              the in-domain reference, and the difference is the transfer gap.

Writes under audits/external/ only.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA
from data import BKTree, _cluster_duplicates, _discover_records, load_manifest, normalize_name, open_image
from dataset_registry import DatasetSpec

WORKSPACE_ROOT = Path(__file__).resolve().parent
SOURCES = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
TAXONOMY = WORKSPACE_ROOT / "configs" / "taxonomy_map_external.json"
OUTPUT_DIR = WORKSPACE_ROOT / "audits" / "external"
MANIFEST_DIR = WORKSPACE_ROOT / "data" / "external_manifests"
# Study runs and manifests; overridable (--runs-root / --study-manifest-dir) to evaluate archived runs.
RUNS_ROOT = WORKSPACE_ROOT / "runs"
STUDY_MANIFEST_DIR = WORKSPACE_ROOT / "data" / "manifests"

EXTERNAL = {
    "tea_sickness_kenya": DatasetSpec(
        key="tea_sickness_kenya", display_name="Tea sickness dataset (Kenya)",
        source_url="https://data.mendeley.com/datasets/j32xdt2ff5/2", license="CC BY 4.0",
        expected_classes=8, root=Path("data/external/tea_sickness"), doi="10.17632/j32xdt2ff5.2",
        repository_version="2",
        notes=("Kimutai and Foerster; Johnstone Boiyon farm, Bomet county, Kenya; clone 1510.",),
    ),
    "tealeafdiseasebd": DatasetSpec(
        key="tealeafdiseasebd", display_name="TeaLeafDiseaseBD (Bangladesh, black background)",
        source_url="https://data.mendeley.com/datasets/jcvxm4gh7d/3", license="CC BY 4.0",
        expected_classes=7, root=Path("data/external/tealeafdiseasebd"), doi="10.17632/jcvxm4gh7d.3",
        repository_version="3",
        notes=("Munna et al. (2026); Sylhet, Sreemangal, Habiganj; same region as TeaLeafBD, so the "
               "cross-dataset duplicate check against TeaLeafBD matters.",),
    ),
}


def load_taxonomy() -> dict:
    raw = json.loads(TAXONOMY.read_text(encoding="utf-8"))
    return {key: {normalize_name(label): canon for label, canon in mapping.items()}
            for key, mapping in raw.items() if not key.startswith("_")}


def cmd_prepare(args) -> None:
    spec = EXTERNAL[args.dataset]
    spec = dataclasses.replace(spec, root=args.root,
                               raw_subdir=args.raw_subdir or spec.raw_subdir,
                               augmented_subdir=args.augmented_subdir or spec.augmented_subdir)
    df, invalid = _discover_records(spec, args.root.resolve(), None, False)
    df = df[~df["is_augmented"]].reset_index(drop=True)
    observed = sorted(df["label"].unique())
    if spec.expected_classes is not None and len(observed) != spec.expected_classes:
        raise ValueError(f"{spec.display_name}: expected {spec.expected_classes} classes, found {observed}")
    mapping = load_taxonomy()[spec.key]
    unmapped = [label for label in observed if label not in mapping]
    if unmapped:
        raise ValueError(f"Labels missing from {TAXONOMY.name} for {spec.key}: {unmapped}. "
                         "Add them (mapped or null) before evaluating.")
    df, conflicts = _cluster_duplicates(df, args.hamming if args.hamming is not None else DATA.near_duplicate_hamming)
    df["split"], df["include"], df["excluded_reason"] = "test", True, ""
    df["label_idx"] = df["label"].map({name: i for i, name in enumerate(observed)})
    df["sample_id"] = [f"{spec.key}:{hashlib.sha1(rel.encode()).hexdigest()[:20]}" for rel in df["relative_path"]]
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    out = args.manifest_dir / f"{spec.key}.csv"
    df.to_csv(out, index=False)
    summary = {"dataset": spec.to_dict(), "n_raw_images": int(len(df)), "n_invalid": len(invalid),
               "class_counts": df["label"].value_counts().to_dict(),
               "n_duplicate_groups": int(df["group_id"].nunique()), "n_conflicts": len(conflicts),
               "hamming": args.hamming if args.hamming is not None else DATA.near_duplicate_hamming}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_raw_images", "class_counts", "n_conflicts")}, indent=2))


def _locked_models(source: str, device):
    import torch

    from data import build_transforms
    from model_factory import build_from_spec
    from model_spec import ModelSpec

    root = RUNS_ROOT / source
    selection = json.loads((root / "selection" / "selection.json").read_text(encoding="utf-8"))
    models = []
    for path in sorted((root / "test_evaluation").glob("*/seed_*/test_metrics.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = torch.load(record["checkpoint"], map_location="cpu", weights_only=False)
        spec = ModelSpec.from_dict(checkpoint["model_spec"])
        model = build_from_spec(spec, len(checkpoint["class_to_idx"]), pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        models.append({"model_id": record["model_id"], "model": model.to(device).eval(),
                       "transform": build_transforms(spec.resolution, train=False), "resolution": spec.resolution,
                       "class_to_idx": checkpoint["class_to_idx"],
                       "is_selected": record["model_id"] == selection["selected_model_id"]})
    return models


def _probabilities(entry, paths, device, batch_size=64) -> np.ndarray:
    import torch
    from PIL import Image

    out = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with open_image(path) as image:
                    images.append(entry["transform"](image.convert("RGB")))
            logits = entry["model"](torch.stack(images).to(device))
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out)


def _restrict(probs, class_to_idx, source_map, shared):
    """Sum probabilities within each shared canonical class; return canonical index predictions."""
    grouped = np.zeros((len(probs), len(shared)))
    for local, idx in class_to_idx.items():
        canon = source_map.get(normalize_name(local))
        if canon in shared:
            grouped[:, shared.index(canon)] += probs[:, idx]
    return grouped.argmax(1)


def _macro_f1(y, pred, k):
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def _decontaminate(target: pd.DataFrame, source: pd.DataFrame, tau: int):
    source_sha = set(source["sha256"])
    tree = BKTree()
    for i, value in enumerate(source["dhash64"]):
        tree.add(int(value), i)
    keep, excluded = [], []
    for row in target.itertuples():
        exact = row.sha256 in source_sha
        near = bool(tree.query(int(row.dhash64), tau))
        if exact or near:
            excluded.append({"sample_id": row.sample_id, "exact": exact, "near": near})
        else:
            keep.append(row.Index)
    return target.loc[keep], excluded


def _nearest_hamming(target: pd.DataFrame, source: pd.DataFrame) -> int | None:
    """Smallest perceptual-hash distance between any target image and any source image."""
    if target.empty or source.empty:
        return None
    mask = (1 << 64) - 1

    def words(values):
        return np.array([[(int(v) >> (64 * k)) & mask for k in range(4)] for v in values], dtype=np.uint64)

    src, tgt = words(source["dhash64"]), words(target["dhash64"])
    return int(min(np.bitwise_count(src ^ row).sum(axis=1).min() for row in tgt))


def _targets(args, source: str):
    """(name, kind, rows) for every transfer target of `source`: study test splits and external sets."""
    for target in args.internal_targets:
        if target == source:
            continue
        manifest = STUDY_MANIFEST_DIR / f"{target}.csv"
        frame = load_manifest(manifest, verify_paths=False)
        yield target, "internal", frame[frame["include"] & (frame["split"] == "test") & ~frame["is_augmented"]]
    for external in args.externals:
        manifest = args.manifest_dir / f"{external}.csv"
        if not manifest.exists():
            print(f"{external}: no external manifest (run prepare first), skipped")
            continue
        yield external, "external", load_manifest(manifest, verify_paths=False)


def cmd_evaluate(args) -> None:
    import torch

    from metrics import mcnemar_test
    from stats import holm_adjust

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    taxonomy = load_taxonomy()
    tau = args.hamming if args.hamming is not None else DATA.near_duplicate_hamming
    rng = np.random.default_rng(args.seed)
    results, comparisons, exclusions = [], [], {}
    for source in args.sources:
        if not (RUNS_ROOT / source / "selection" / "selection.json").exists():
            print(f"{source}: no locked selection yet, skipped as a source")
            continue
        src = load_manifest(STUDY_MANIFEST_DIR / f"{source}.csv", verify_paths=False)
        src_trainval = src[src["include"] & src["split"].isin(["train", "val"])]
        src_test = src[src["include"] & (src["split"] == "test") & ~src["is_augmented"]]
        models = _locked_models(source, device)
        for target_name, kind, rows in _targets(args, source):
            shared = sorted({c for c in taxonomy[source].values() if c} & {c for c in taxonomy[target_name].values() if c})
            if len(shared) < 2:
                print(f"{source} -> {target_name}: fewer than 2 shared classes, skipped")
                continue
            rows = rows.assign(canon=rows["label"].map(lambda l: taxonomy[target_name].get(normalize_name(l))))
            target = rows[rows["canon"].isin(shared)]
            target, excluded = _decontaminate(target, src_trainval, tau)
            empty = [c for c in shared if not (target["canon"] == c).any()]
            if empty:
                raise ValueError(f"{source} -> {target_name}: no target images left for {empty} after "
                                 "decontamination; macro-F1 would be undefined for these classes.")
            nearest = _nearest_hamming(target, src_trainval)
            exclusions[f"{source}->{target_name}"] = {"excluded": excluded, "nearest_hamming_after_exclusion": nearest}
            reference = src_test.assign(canon=src_test["label"].map(lambda l: taxonomy[source].get(normalize_name(l))))
            reference = reference[reference["canon"].isin(shared)]
            y_tgt = target["canon"].map(shared.index).to_numpy()
            y_ref = reference["canon"].map(shared.index).to_numpy()
            k = len(shared)
            boots = [rng.integers(0, len(y_tgt), len(y_tgt)) for _ in range(args.n_bootstrap)]
            preds = {}
            for m in models:
                p_tgt = _restrict(_probabilities(m, target["path"].tolist(), device), m["class_to_idx"], taxonomy[source], shared)
                p_ref = _restrict(_probabilities(m, reference["path"].tolist(), device), m["class_to_idx"], taxonomy[source], shared)
                preds[m["model_id"]] = p_tgt
                f1_tgt, f1_ref = _macro_f1(y_tgt, p_tgt, k), _macro_f1(y_ref, p_ref, k)
                ci = np.quantile([_macro_f1(y_tgt[b], p_tgt[b], k) for b in boots], [0.025, 0.975])
                recall = {c: float(np.mean(p_tgt[y_tgt == i] == i)) for i, c in enumerate(shared)}
                results.append({"source": source, "target": target_name, "target_kind": kind,
                                "model_id": m["model_id"], "is_selected": m["is_selected"],
                                "shared_classes": "|".join(shared), "n_target_images": len(y_tgt),
                                "n_excluded_duplicates": len(excluded), "nearest_hamming": nearest,
                                "target_macro_f1": f1_tgt, "ci95_low": ci[0], "ci95_high": ci[1],
                                "target_accuracy": float(np.mean(p_tgt == y_tgt)),
                                "in_domain_macro_f1_same_classes": f1_ref, "transfer_gap": f1_ref - f1_tgt,
                                **{f"recall_{c}": r for c, r in recall.items()}})
            # Saved for per-class error analysis (tools/transfer_errors.py).
            prediction_dir = args.output_dir / "predictions"
            prediction_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(prediction_dir / f"{source}__{target_name}.npz", y_true=y_tgt,
                                sample_ids=target["sample_id"].to_numpy(dtype=str), paths=target["path"].to_numpy(dtype=str),
                                classes=np.array(shared), **{f"pred|{mid}": p for mid, p in preds.items()},
                                selected=np.array(next(m["model_id"] for m in models if m["is_selected"])))
            selected = next(m["model_id"] for m in models if m["is_selected"])
            rows_cmp = []
            for m in models:
                if m["model_id"] == selected:
                    continue
                mc = mcnemar_test(y_tgt, preds[selected], preds[m["model_id"]])
                diffs = [_macro_f1(y_tgt[b], preds[selected][b], k) - _macro_f1(y_tgt[b], preds[m["model_id"]][b], k)
                         for b in boots]
                rows_cmp.append({"source": source, "target": target_name, "target_kind": kind,
                                 "reference": selected, "comparison": m["model_id"], **mc,
                                 "macro_f1_difference": _macro_f1(y_tgt, preds[selected], k) - _macro_f1(y_tgt, preds[m["model_id"]], k),
                                 "diff_ci95_low": float(np.quantile(diffs, 0.025)),
                                 "diff_ci95_high": float(np.quantile(diffs, 0.975))})
            for row, p in zip(rows_cmp, holm_adjust([r["p_value"] for r in rows_cmp])):
                row["p_holm"] = p
            comparisons += rows_cmp
            print(f"{source} -> {target_name} ({kind}): {len(y_tgt)} images, {len(excluded)} excluded, "
                  f"nearest hash distance {nearest}, classes {shared}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output_dir / "transfer_results.csv", index=False)
    pd.DataFrame(comparisons).to_csv(args.output_dir / "transfer_comparisons.csv", index=False)
    (args.output_dir / "transfer_exclusions.json").write_text(json.dumps(exclusions, indent=2), encoding="utf-8")
    if results:
        print(pd.DataFrame(results)[["source", "target", "model_id", "target_macro_f1",
                                     "in_domain_macro_f1_same_classes", "transfer_gap"]].round(3).to_string(index=False))


def main() -> None:
    global RUNS_ROOT, STUDY_MANIFEST_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--dataset", required=True, choices=sorted(EXTERNAL))
    prep.add_argument("--root", required=True, type=Path)
    prep.add_argument("--raw-subdir")
    prep.add_argument("--augmented-subdir")
    prep.add_argument("--hamming", type=int)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--sources", nargs="+", default=SOURCES)
    ev.add_argument("--externals", nargs="*", default=sorted(EXTERNAL))
    ev.add_argument("--internal-targets", nargs="*", default=SOURCES,
                    help="Study datasets whose test split is used as a transfer target (the source itself is skipped)")
    ev.add_argument("--hamming", type=int)
    ev.add_argument("--n-bootstrap", type=int, default=2000)
    ev.add_argument("--seed", type=int, default=2026)
    ev.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    for p in (prep, ev):
        p.add_argument("--manifest-dir", type=Path, default=MANIFEST_DIR)
    ev.add_argument("--runs-root", type=Path, default=RUNS_ROOT, help="Study run directory (default runs/)")
    ev.add_argument("--study-manifest-dir", type=Path, default=STUDY_MANIFEST_DIR,
                    help="Study manifests (default data/manifests/)")
    args = parser.parse_args()
    RUNS_ROOT = getattr(args, "runs_root", RUNS_ROOT)
    STUDY_MANIFEST_DIR = getattr(args, "study_manifest_dir", STUDY_MANIFEST_DIR)
    {"prepare": cmd_prepare, "evaluate": cmd_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
