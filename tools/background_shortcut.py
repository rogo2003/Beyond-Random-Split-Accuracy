"""Background shortcut test for the locked models.

Uses the automatic leaf masks (tools/leaf_masks.py; plain-background test
images only) to build three versions of each test image:

* original      unchanged;
* leaf_only     everything outside the leaf (mask dilated by 1% of the image
                size) replaced by neutral grey (128);
* background_only  the leaf's bounding box, enlarged by 5% of the image size on
                each side, replaced by neutral grey, so that neither leaf
                texture nor leaf shape is visible.

Every locked model (selected + baselines) is evaluated on the same images.
Reported per model and condition: accuracy and macro-F1. For background_only,
accuracy is compared with the larger of 1/C and the majority-class share with
a one-sided exact binomial test; accuracy clearly above that level means the
background alone carries label information the model uses (a shortcut).
Background reliance = accuracy(original) - accuracy(leaf_only).

Reads runs/, data/manifests/ and the mask manifests; writes under
audits/background_shortcut/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import open_image  # model inputs come from the shared image cache

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "audits" / "background_shortcut"
MASK_DIR = ROOT / "audits" / "xai_masks"
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
GREY = 128


def variants(image: Image.Image, mask: np.ndarray) -> dict:
    from scipy import ndimage

    array = np.asarray(image.convert("RGB")).copy()
    h, w = mask.shape
    grow = max(1, int(round(0.01 * max(h, w))))
    leaf = ndimage.binary_dilation(mask, iterations=grow)
    leaf_only = array.copy()
    leaf_only[~leaf] = GREY
    ys, xs = np.nonzero(mask)
    pad_y, pad_x = int(round(0.05 * h)), int(round(0.05 * w))
    background_only = array.copy()
    background_only[max(0, ys.min() - pad_y):min(h, ys.max() + pad_y + 1),
                    max(0, xs.min() - pad_x):min(w, xs.max() + pad_x + 1)] = GREY
    return {"original": Image.fromarray(array), "leaf_only": Image.fromarray(leaf_only),
            "background_only": Image.fromarray(background_only)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--mask-dir", type=Path, default=MASK_DIR)
    parser.add_argument("--per-class", type=int, help="Sample at most N masked images per class (default: all)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs",
                        help="Study run directory (default runs/); also used to load the locked models")
    parser.add_argument("--study-manifest-dir", type=Path, default=ROOT / "data" / "manifests")
    args = parser.parse_args()
    import external_test  # _locked_models reads its RUNS_ROOT
    external_test.RUNS_ROOT = args.runs_root

    import torch
    from scipy.stats import binomtest

    from data import load_manifest
    from external_test import _locked_models, _macro_f1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, records = [], []
    for dataset in args.datasets:
        mask_manifest = args.mask_dir / dataset / "mask_manifest.csv"
        if not (args.runs_root / dataset / "selection" / "selection.json").exists() or not mask_manifest.exists():
            print(f"{dataset}: no locked selection or no mask manifest, skipped")
            continue
        manifest = load_manifest(args.study_manifest_dir / f"{dataset}.csv", verify_paths=False)
        test = manifest[manifest["include"] & (manifest["split"] == "test") & ~manifest["is_augmented"]]
        masks = pd.read_csv(mask_manifest)
        test = test.merge(masks, on="sample_id").sort_values("sample_id")
        if args.per_class:
            rng = np.random.default_rng(args.seed)
            test = pd.concat([g.loc[rng.choice(g.index.to_numpy(), size=min(args.per_class, len(g)), replace=False)]
                              for _, g in test.groupby("label")]).sort_values("sample_id")
        models = _locked_models(dataset, device)
        class_to_idx = models[0]["class_to_idx"]
        y = test["label"].map(class_to_idx).to_numpy()
        k = len(class_to_idx)
        chance = max(1.0 / k, float(np.bincount(y, minlength=k).max() / len(y)))
        predictions = {m["model_id"]: {c: [] for c in ("original", "leaf_only", "background_only")} for m in models}
        for n, row in enumerate(test.itertuples()):
            with open_image(row.path) as image:
                mask = np.asarray(Image.open(row.mask_path).convert("L")) > 0
                versions = variants(image, mask)
            if n == 0:
                for c, img in versions.items():
                    img.save(args.output_dir / f"example_{dataset}_{c}.jpg", quality=90)
            for m in models:
                batch = torch.stack([m["transform"](versions[c]) for c in ("original", "leaf_only", "background_only")]).to(device)
                with torch.inference_mode():
                    pred = m["model"](batch).argmax(1).cpu().numpy()
                for c, p in zip(("original", "leaf_only", "background_only"), pred):
                    predictions[m["model_id"]][c].append(int(p))
        # Per-image predictions, so results can be re-analysed on subsets (e.g. by mask quality).
        for m in models:
            records.append(pd.DataFrame({"dataset": dataset, "model_id": m["model_id"], "sample_id": test["sample_id"].to_numpy(),
                                         "y_true": y, **{f"pred_{c}": p for c, p in predictions[m["model_id"]].items()}}))
        for m in models:
            acc = {c: float(np.mean(np.array(p) == y)) for c, p in predictions[m["model_id"]].items()}
            background_correct = int(np.sum(np.array(predictions[m["model_id"]]["background_only"]) == y))
            rows.append({
                "dataset": dataset, "model_id": m["model_id"], "is_selected": m["is_selected"], "n_images": len(y),
                "n_classes": k, "chance_level": chance,
                **{f"accuracy_{c}": a for c, a in acc.items()},
                **{f"macro_f1_{c}": _macro_f1(y, np.array(p), k) for c, p in predictions[m["model_id"]].items()},
                "background_reliance": acc["original"] - acc["leaf_only"],
                "background_only_p_above_chance": float(binomtest(background_correct, len(y), chance, alternative="greater").pvalue),
            })
        print(f"{dataset}: {len(y)} masked test images, chance level {chance:.3f}")
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "background_shortcut_results.csv", index=False)
    if records:
        pd.concat(records, ignore_index=True).to_csv(args.output_dir / "background_shortcut_per_image.csv", index=False)
    if not frame.empty:
        print(frame[["dataset", "model_id", "accuracy_original", "accuracy_leaf_only", "accuracy_background_only",
                     "chance_level", "background_only_p_above_chance"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
