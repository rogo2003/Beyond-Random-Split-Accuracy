"""Lesion-level Grad-CAM++ localization on an external dataset with lesion boxes.

TeaLeafDiseaseBD (Munna et al., 2026) ships YOLO-format bounding boxes around
lesions. This tool asks whether the locked models' Grad-CAM++ maps point at
the annotated lesions:

* Images: external test images of the diseased canonical classes each source
  shares with the external dataset (healthy leaves have no lesions), with at
  least one box. Up to N per class are sampled by true class only (seed 2026),
  so every model is audited on the same images.
* Models: the locked checkpoints of each source (selected model and baselines),
  applied unchanged.
* Maps: Grad-CAM++ for the source class mapped to the image's true canonical
  class ("true") and for the predicted class after restricting predictions to
  the shared classes ("predicted").
* Metrics (via xai.localization_metrics, which applies the evaluation
  resize/crop to the mask): pointing game (saliency maximum inside a lesion
  box), energy inside the boxes, and the lesion-focus ratio (energy fraction /
  box area fraction; 1 = uniform map). The chance level of the pointing game
  is the box area fraction, reported alongside.

YOLO labels are read from a .txt file with the image's stem, either next to
the image or in a parallel ``labels`` directory (``images`` -> ``labels``).
Each line is ``class x_centre y_centre width height`` in normalized units; all
boxes are merged into one lesion mask.

Writes masks, per-image records, a summary and a box QC sheet under
audits/lesion_localization/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import open_image  # model inputs come from the shared image cache

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = WORKSPACE_ROOT / "audits" / "lesion_localization"


def yolo_label_path(image_path: Path) -> Path | None:
    candidates = [image_path.with_suffix(".txt")]
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            candidates.append(Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt"))
            break
    return next((c for c in candidates if c.exists()), None)


def read_boxes(label_path: Path, width: int, height: int):
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, xc, yc, bw, bh = map(float, parts[:5])
        x0, x1 = (xc - bw / 2) * width, (xc + bw / 2) * width
        y0, y1 = (yc - bh / 2) * height, (yc + bh / 2) * height
        boxes.append((max(0, x0), max(0, y0), min(width, x1), min(height, y1)))
    return boxes


def lesion_mask(image_path: Path, out_path: Path) -> tuple[Path, float, int] | None:
    label = yolo_label_path(image_path)
    if label is None:
        return None
    with Image.open(image_path) as image:
        width, height = image.size
    boxes = read_boxes(label, width, height)
    if not boxes:
        return None
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for box in boxes:
        draw.rectangle(box, fill=255)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(out_path)
    return out_path, float(np.asarray(mask).mean() / 255.0), len(boxes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--external", default="tealeafdiseasebd")
    parser.add_argument("--sources", nargs="+", default=["tea_leaf_disease", "tealeafbd", "sri_lankan"])
    parser.add_argument("--samples-per-class", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--manifest-dir", type=Path, default=WORKSPACE_ROOT / "data" / "external_manifests")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    import torch

    from data import load_manifest, normalize_name
    from external_test import _locked_models, _restrict, load_taxonomy
    from xai import gradcam_map, localization_metrics

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    taxonomy = load_taxonomy()
    external = load_manifest(args.manifest_dir / f"{args.external}.csv", verify_paths=False)
    external["canon"] = external["label"].map(lambda l: taxonomy[args.external].get(normalize_name(l)))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Lesion masks for every diseased external image with boxes (shared across sources).
    mask_rows = []
    for row in external[external["canon"].notna() & (external["canon"] != "healthy")].itertuples():
        made = lesion_mask(Path(row.path), args.output_dir / "masks" / f"{row.sample_id.replace(':', '_')}.png")
        if made:
            mask_rows.append({"sample_id": row.sample_id, "path": row.path, "canon": row.canon,
                              "mask_path": str(made[0]), "box_area_fraction": made[1], "n_boxes": made[2]})
    masks = pd.DataFrame(mask_rows)
    if masks.empty:
        raise SystemExit("No lesion boxes found; check the YOLO label location (see --help).")
    _qc_sheet(masks, args.output_dir / "box_qc_sheet.png", args.seed)

    records = []
    for source in args.sources:
        if not (WORKSPACE_ROOT / "runs" / source / "selection" / "selection.json").exists():
            print(f"{source}: no locked selection yet, skipped")
            continue
        shared = sorted({c for c in taxonomy[source].values() if c} & {c for c in taxonomy[args.external].values() if c})
        diseased = [c for c in shared if c != "healthy"]
        pool = masks[masks["canon"].isin(diseased)]
        rng = np.random.default_rng(args.seed)
        picked = pd.concat([g.loc[rng.choice(g.index.to_numpy(), size=min(args.samples_per_class, len(g)), replace=False)]
                            for _, g in pool.groupby("canon")]) if not pool.empty else pool
        models = _locked_models(source, device)
        for m in models:
            canon_to_local = {taxonomy[source].get(normalize_name(local)): idx for local, idx in m["class_to_idx"].items()}
            resolution = m["resolution"]
            for row in picked.itertuples():
                with open_image(row.path) as image:
                    x = m["transform"](image.convert("RGB")).unsqueeze(0).to(device)
                with torch.inference_mode():
                    probs = torch.softmax(m["model"](x), dim=1).cpu().numpy()
                predicted_canon = shared[_restrict(probs, m["class_to_idx"], taxonomy[source], shared)[0]]
                for target_type, canon in (("true", row.canon), ("predicted", predicted_canon)):
                    heatmap = gradcam_map(m["model"], x, canon_to_local[canon])
                    loc = localization_metrics(heatmap, row.mask_path, resolution)
                    records.append({"source": source, "model_id": m["model_id"], "is_selected": m["is_selected"],
                                    "sample_id": row.sample_id, "true_class": row.canon,
                                    "predicted_class": predicted_canon, "correct": predicted_canon == row.canon,
                                    "target_type": target_type, "pointing_game": loc["pointing_game"],
                                    "energy_inside_lesions": loc["energy_inside_mask"],
                                    "lesion_area_fraction": loc["mask_area_fraction"],
                                    "lesion_focus_ratio": loc["energy_inside_mask"] / max(loc["mask_area_fraction"], 1e-12)})
            print(f"{source}: {m['model_id']} done ({len(picked)} images)")
    frame = pd.DataFrame(records)
    frame.to_csv(args.output_dir / "lesion_localization_records.csv", index=False)
    true_maps = frame[frame["target_type"] == "true"]
    summary = true_maps.groupby(["source", "model_id", "is_selected"]).agg(
        n_images=("sample_id", "nunique"), accuracy=("correct", "mean"),
        pointing_game=("pointing_game", "mean"), pointing_chance=("lesion_area_fraction", "mean"),
        median_energy_inside=("energy_inside_lesions", "median"), median_focus_ratio=("lesion_focus_ratio", "median"),
    ).reset_index()
    correct_only = true_maps[true_maps["correct"]].groupby(["source", "model_id"]).agg(
        pointing_game_correct=("pointing_game", "mean"), median_focus_ratio_correct=("lesion_focus_ratio", "median"),
    ).reset_index()
    summary = summary.merge(correct_only, on=["source", "model_id"], how="left")
    summary.to_csv(args.output_dir / "lesion_localization_summary.csv", index=False)
    (args.output_dir / "run_config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    print(summary.round(3).to_string(index=False))


def _qc_sheet(masks: pd.DataFrame, path: Path, seed: int, n: int = 18) -> None:
    picks = masks.sample(min(n, len(masks)), random_state=seed)
    tile, cols = 180, 6
    sheet = Image.new("RGB", (tile * cols, tile * int(np.ceil(len(picks) / cols))), "white")
    for i, row in enumerate(picks.itertuples()):
        with Image.open(row.path) as image:
            image = image.convert("RGB")
        label = yolo_label_path(Path(row.path))
        draw = ImageDraw.Draw(image)
        for box in read_boxes(label, *image.size):
            draw.rectangle(box, outline=(255, 0, 0), width=max(2, image.size[0] // 150))
        image.thumbnail((tile - 4, tile - 4))
        sheet.paste(image, ((i % cols) * tile, (i // cols) * tile))
    sheet.save(path)


if __name__ == "__main__":
    main()
