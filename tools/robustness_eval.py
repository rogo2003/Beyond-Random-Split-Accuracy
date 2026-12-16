"""Robustness of the locked models to synthetic field-capture corruptions.

Protocol (fixed before any corrupted result is seen), after Hendrycks and
Dietterich (ICLR 2019):

* Only the locked test checkpoints are evaluated (the selected model and the
  validation-selected seed of every baseline); nothing is retrained or
  re-selected.
* Eight corruptions that mimic smartphone capture in the field, each at five
  severities: Gaussian noise (sensor noise in low light), Gaussian blur
  (defocus), motion blur (hand shake), over- and under-exposure, low contrast
  (haze, glare), JPEG compression (messaging apps) and random occlusion
  (fingers, debris, overlapping leaves).
* Every corruption is applied once per test image to a common working copy
  (shorter side resized to 256 px), with a random stream seeded by the image,
  corruption and severity. All models therefore see identical corrupted
  images, and each then applies its own evaluation resize and centre crop.
* Reported per model: macro-F1 and accuracy per corruption and severity, the
  mean over severities, relative robustness (corrupted / clean macro-F1),
  corruption error normalized by a reference model (mCE, as in ImageNet-C,
  using 1 - macro-F1 as the error), and the share of predictions that change
  relative to the clean image (flip rate). A paired bootstrap over test images
  gives a 95% interval for the difference in mean corrupted macro-F1 between
  the selected model and each baseline.

Reads runs/ and data/manifests/ only; writes under audits/robustness/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import open_image  # model inputs come from the shared image cache

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
OUTPUT_DIR = WORKSPACE_ROOT / "audits" / "robustness"
# Overridable (--runs-root / --study-manifest-dir) to evaluate archived runs.
RUNS_ROOT = WORKSPACE_ROOT / "runs"
STUDY_MANIFEST_DIR = WORKSPACE_ROOT / "data" / "manifests"
WORKING_SHORT_SIDE = 256
REFERENCE_BACKBONE = "baseline__resnet18_r224_d0.2"

# Severity 1..5 parameters, fixed in advance.
SEVERITY = {
    "gaussian_noise": [0.04, 0.08, 0.12, 0.18, 0.26],      # std on the [0, 1] scale
    "gaussian_blur": [1.0, 1.5, 2.5, 3.5, 5.0],            # PIL radius in px at 256 px
    "motion_blur": [5, 9, 13, 17, 23],                      # kernel length in px
    "overexposure": [1.25, 1.5, 1.75, 2.0, 2.5],            # brightness factor
    "underexposure": [0.8, 0.65, 0.5, 0.4, 0.3],            # brightness factor
    "low_contrast": [0.75, 0.6, 0.45, 0.35, 0.25],          # contrast factor
    "jpeg": [30, 20, 15, 10, 7],                            # JPEG quality
    "occlusion": [0.05, 0.10, 0.15, 0.20, 0.30],            # occluded area fraction
}


def _rng(sample_id: str, corruption: str, severity: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{sample_id}|{corruption}|{severity}".encode()).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def _working_copy(path: str, short_side: int | None = None) -> Image.Image:
    with open_image(path) as image:
        image = image.convert("RGB")
    w, h = image.size
    scale = (short_side or WORKING_SHORT_SIDE) / min(w, h)
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)


def _motion_kernel(length: int, angle: float) -> np.ndarray:
    kernel = np.zeros((length, length), dtype=np.float32)
    centre = (length - 1) / 2
    for t in np.linspace(-centre, centre, 4 * length):
        x = int(round(centre + t * np.cos(angle)))
        y = int(round(centre + t * np.sin(angle)))
        kernel[y, x] = 1.0
    return kernel / kernel.sum()


def corrupt(image: Image.Image, corruption: str, severity: int, rng: np.random.Generator,
            pixel_scale: float = 1.0) -> Image.Image:
    """pixel_scale rescales the parameters given in pixels (blur radius, motion length), which are
    defined for a 256 px working copy, to a working copy of another size."""
    level = SEVERITY[corruption][severity - 1]
    if corruption == "gaussian_blur":
        level = level * pixel_scale
    elif corruption == "motion_blur":
        level = max(1, int(round(level * pixel_scale)))
    if corruption == "gaussian_noise":
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = np.clip(array + rng.normal(0.0, level, array.shape), 0.0, 1.0)
        return Image.fromarray((array * 255).round().astype(np.uint8))
    if corruption == "gaussian_blur":
        return image.filter(ImageFilter.GaussianBlur(radius=level))
    if corruption == "motion_blur":
        from scipy.ndimage import convolve

        kernel = _motion_kernel(int(level), float(rng.uniform(0, np.pi)))
        array = np.asarray(image, dtype=np.float32)
        blurred = np.stack([convolve(array[..., c], kernel, mode="reflect") for c in range(3)], axis=-1)
        return Image.fromarray(np.clip(blurred, 0, 255).round().astype(np.uint8))
    if corruption in ("overexposure", "underexposure"):
        return ImageEnhance.Brightness(image).enhance(level)
    if corruption == "low_contrast":
        return ImageEnhance.Contrast(image).enhance(level)
    if corruption == "jpeg":
        from io import BytesIO

        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=int(level))
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")
    if corruption == "occlusion":
        w, h = image.size
        side_w = int(round(np.sqrt(level) * w))
        side_h = int(round(np.sqrt(level) * h))
        x0 = int(rng.integers(0, max(1, w - side_w + 1)))
        y0 = int(rng.integers(0, max(1, h - side_h + 1)))
        array = np.asarray(image).copy()
        array[y0:y0 + side_h, x0:x0 + side_w] = 128
        return Image.fromarray(array)
    raise ValueError(f"Unknown corruption {corruption!r}")


def _fast_macro_f1(y, pred, n_classes) -> float:
    cm = np.bincount(y * n_classes + pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def _load_models(dataset: str, device):
    import torch

    from data import build_transforms
    from model_factory import build_from_spec
    from model_spec import ModelSpec

    root = RUNS_ROOT / dataset
    selection = json.loads((root / "selection" / "selection.json").read_text(encoding="utf-8"))
    models = []
    for path in sorted((root / "test_evaluation").glob("*/seed_*/test_metrics.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = torch.load(record["checkpoint"], map_location="cpu", weights_only=False)
        spec = ModelSpec.from_dict(checkpoint["model_spec"])
        model = build_from_spec(spec, len(checkpoint["class_to_idx"]), pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        models.append({
            "model_id": record["model_id"], "model": model.to(device).eval(),
            "transform": build_transforms(spec.resolution, train=False),
            "is_selected": record["model_id"] == selection["selected_model_id"],
            "class_to_idx": checkpoint["class_to_idx"], "resolution": spec.resolution,
        })
    return models


def _predict(entry, images, device, batch_size=64) -> np.ndarray:
    import torch

    predictions = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = torch.stack([entry["transform"](img) for img in images[start:start + batch_size]]).to(device)
            predictions.append(entry["model"](batch).argmax(1).cpu().numpy())
    return np.concatenate(predictions)


def run(args) -> None:
    import torch

    from data import load_manifest

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    corruptions = args.corruptions or list(SEVERITY)
    rows, bootstrap_rows = [], []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        root = RUNS_ROOT / dataset
        if not (root / "selection" / "selection.json").exists():
            print(f"{dataset}: no locked selection yet, skipped")
            continue
        manifest = load_manifest(STUDY_MANIFEST_DIR / f"{dataset}.csv", verify_paths=False)
        test = manifest[manifest["include"] & (manifest["split"] == "test")].sort_values("sample_id").reset_index(drop=True)
        if args.limit_images:
            test = test.head(args.limit_images)
        models = _load_models(dataset, device)
        class_to_idx = models[0]["class_to_idx"]
        y = test["label"].map(class_to_idx).to_numpy()
        n_classes = len(class_to_idx)
        # Working copies: one shared 256 px copy (original protocol), or one per input resolution at
        # that resolution's evaluation short side, so that the clean images are exactly the images of
        # the locked test evaluation (no second, near-identity resampling of large originals).
        if args.geometry == "per_resolution":
            sides = {m["resolution"]: int(round(m["resolution"] * 1.14)) for m in models}
        else:
            sides = {m["resolution"]: WORKING_SHORT_SIDE for m in models}
        copies = {side: [_working_copy(p, side) for p in test["path"]] for side in set(sides.values())}
        clean_pred = {m["model_id"]: _predict(m, copies[sides[m["resolution"]]], device) for m in models}
        predictions = {m["model_id"]: {("clean", 0): clean_pred[m["model_id"]]} for m in models}
        for m in models:
            rows.append({"dataset": dataset, "model_id": m["model_id"], "is_selected": m["is_selected"],
                         "corruption": "clean", "severity": 0, "n_test": len(y),
                         "macro_f1": _fast_macro_f1(y, clean_pred[m["model_id"]], n_classes),
                         "accuracy": float(np.mean(clean_pred[m["model_id"]] == y)), "flip_rate": 0.0})
        for corruption in corruptions:
            for severity in args.severities:
                corrupted = {side: [corrupt(img, corruption, severity, _rng(sid, corruption, severity),
                                            side / WORKING_SHORT_SIDE)
                                    for img, sid in zip(copy, test["sample_id"])]
                             for side, copy in copies.items()}
                if args.save_examples and severity in (1, 3, 5):
                    corrupted[max(corrupted)][0].save(args.output_dir / f"example_{dataset}_{corruption}_s{severity}.jpg", quality=92)
                for m in models:
                    pred = _predict(m, corrupted[sides[m["resolution"]]], device)
                    predictions[m["model_id"]][(corruption, severity)] = pred
                    rows.append({"dataset": dataset, "model_id": m["model_id"], "is_selected": m["is_selected"],
                                 "corruption": corruption, "severity": severity, "n_test": len(y),
                                 "macro_f1": _fast_macro_f1(y, pred, n_classes),
                                 "accuracy": float(np.mean(pred == y)),
                                 "flip_rate": float(np.mean(pred != clean_pred[m["model_id"]]))})
            print(f"{dataset}: {corruption} done", flush=True)
        np.savez_compressed(args.output_dir / f"predictions_{dataset}.npz", y_true=y,
                            sample_ids=test["sample_id"].to_numpy(),
                            **{f"{mid}|{c}|{s}": p for mid, preds in predictions.items() for (c, s), p in preds.items()})
        bootstrap_rows += _paired_bootstrap(dataset, models, predictions, y, n_classes, args)
    per_condition = pd.DataFrame(rows)
    per_condition.to_csv(args.output_dir / "robustness_per_condition.csv", index=False)
    _summarize(per_condition).to_csv(args.output_dir / "robustness_summary.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(args.output_dir / "robustness_paired_bootstrap.csv", index=False)
    print(_summarize(per_condition).round(4).to_string(index=False))


def _paired_bootstrap(dataset, models, predictions, y, n_classes, args):
    """95% CI for mean corrupted macro-F1 of the selected model minus each baseline."""
    selected = next(m["model_id"] for m in models if m["is_selected"])
    conditions = [k for k in predictions[selected] if k[0] != "clean"]
    rng = np.random.default_rng(args.seed)
    n = len(y)
    samples = [rng.integers(0, n, n) for _ in range(args.n_bootstrap)]

    def mean_f1(model_id, idx):
        return float(np.mean([_fast_macro_f1(y[idx], predictions[model_id][c][idx], n_classes) for c in conditions]))

    rows = []
    for m in models:
        if m["model_id"] == selected:
            continue
        point = mean_f1(selected, np.arange(n)) - mean_f1(m["model_id"], np.arange(n))
        diffs = np.array([mean_f1(selected, idx) - mean_f1(m["model_id"], idx) for idx in samples])
        rows.append({"dataset": dataset, "reference": selected, "comparison": m["model_id"],
                     "mean_corrupted_macro_f1_difference": point,
                     "ci95_low": float(np.quantile(diffs, 0.025)), "ci95_high": float(np.quantile(diffs, 0.975))})
    return rows


def _summarize(per_condition: pd.DataFrame) -> pd.DataFrame:
    clean = per_condition[per_condition["corruption"] == "clean"].set_index(["dataset", "model_id"])["macro_f1"]
    corrupted = per_condition[per_condition["corruption"] != "clean"]
    by_corruption = corrupted.groupby(["dataset", "model_id", "corruption"]).agg(
        macro_f1=("macro_f1", "mean"), flip_rate=("flip_rate", "mean"), error_sum=("macro_f1", lambda s: float((1 - s).sum())),
    ).reset_index()
    reference = by_corruption[by_corruption["model_id"] == REFERENCE_BACKBONE].set_index(["dataset", "corruption"])["error_sum"]
    by_corruption["ce"] = [row.error_sum / reference.get((row.dataset, row.corruption), np.nan)
                           for row in by_corruption.itertuples()]
    summary = by_corruption.groupby(["dataset", "model_id"]).agg(
        mean_corrupted_macro_f1=("macro_f1", "mean"), mean_flip_rate=("flip_rate", "mean"), mce=("ce", "mean"),
    ).reset_index()
    summary["clean_macro_f1"] = [clean.get((r.dataset, r.model_id), np.nan) for r in summary.itertuples()]
    summary["relative_robustness"] = summary["mean_corrupted_macro_f1"] / summary["clean_macro_f1"]
    worst = by_corruption.loc[by_corruption.groupby(["dataset", "model_id"])["macro_f1"].idxmin(), ["dataset", "model_id", "corruption"]]
    return summary.merge(worst.rename(columns={"corruption": "worst_corruption"}), on=["dataset", "model_id"])


def main() -> None:
    global RUNS_ROOT, STUDY_MANIFEST_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--corruptions", nargs="+", choices=list(SEVERITY))
    parser.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit-images", type=int, help="Smoke test on the first N test images only")
    parser.add_argument("--save-examples", action="store_true", help="Save one example image per corruption")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--geometry", choices=["shared256", "per_resolution"], default="shared256",
                        help="shared256: one 256 px working copy for all models (original protocol); "
                             "per_resolution: working copy at each model's evaluation short side")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--study-manifest-dir", type=Path, default=STUDY_MANIFEST_DIR)
    args = parser.parse_args()
    RUNS_ROOT, STUDY_MANIFEST_DIR = args.runs_root, args.study_manifest_dir
    run(args)


if __name__ == "__main__":
    main()
