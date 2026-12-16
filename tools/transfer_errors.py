"""Per-class error analysis of the transfer evaluation (for agronomic interpretation).

Reads the predictions saved by ``external_test.py evaluate`` and writes:

* transfer_per_class_recall.csv  recall of every model per (source, target, class),
                                 plus the selected model vs the baselines' median;
* transfer_confusions.csv        the most frequent true -> predicted confusions per
                                 pair, pooled over all locked models and for the
                                 selected model;
* fig_transfer_confusion.(pdf|png)  row-normalized confusion matrices of the
                                 selected model, one panel per pair;
* errors_<source>__<target>.jpg  up to 3 misclassified images per true class for
                                 the selected model (seeded), captioned true -> predicted,
                                 for visual inspection of symptom similarity.

Writes under audits/external/errors/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "audits" / "external"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--examples-per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    import matplotlib.pyplot as plt

    from make_figures import INK, NAME, SEQUENTIAL, style

    out = args.input_dir / "errors"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((args.input_dir / "predictions").glob("*__*.npz"))
    if not files:
        raise SystemExit(f"No saved transfer predictions under {args.input_dir / 'predictions'}")
    recall_rows, confusion_rows, panels = [], [], []
    for path in files:
        source, target = path.stem.split("__")
        z = np.load(path, allow_pickle=False)
        y, classes, selected = z["y_true"], [str(c) for c in z["classes"]], str(z["selected"])
        preds = {key.split("|", 1)[1]: z[key] for key in z.files if key.startswith("pred|")}
        k = len(classes)
        for model_id, p in preds.items():
            for i, c in enumerate(classes):
                recall_rows.append({"source": source, "target": target, "class": c, "model_id": model_id,
                                    "is_selected": model_id == selected, "n": int(np.sum(y == i)),
                                    "recall": float(np.mean(p[y == i] == i))})
        for scope, models in (("all_models", list(preds)), ("selected", [selected])):
            counts = sum(np.bincount(y * k + preds[m], minlength=k * k).reshape(k, k) for m in models)
            off = [(counts[i, j], i, j) for i in range(k) for j in range(k) if i != j and counts[i, j]]
            for n, i, j in sorted(off, reverse=True)[:5]:
                confusion_rows.append({"source": source, "target": target, "scope": scope, "true": classes[i],
                                       "predicted": classes[j], "count": int(n),
                                       "share_of_true_class": float(n / (len(models) * max(np.sum(y == i), 1)))})
        cm = np.bincount(y * k + preds[selected], minlength=k * k).reshape(k, k)
        panels.append((source, target, classes, cm))
        _error_sheet(z, y, preds[selected], classes, out / f"errors_{source}__{target}.jpg",
                     args.examples_per_class, args.seed)

    recall = pd.DataFrame(recall_rows)
    summary = recall.groupby(["source", "target", "class", "n"]).apply(
        lambda g: pd.Series({"selected_recall": g.loc[g["is_selected"], "recall"].iloc[0],
                             "baseline_median_recall": g.loc[~g["is_selected"], "recall"].median(),
                             "baseline_min_recall": g.loc[~g["is_selected"], "recall"].min(),
                             "baseline_max_recall": g.loc[~g["is_selected"], "recall"].max()}),
        include_groups=False).reset_index()
    recall.to_csv(out / "transfer_per_class_recall_all_models.csv", index=False)
    summary.to_csv(out / "transfer_per_class_recall.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(out / "transfer_confusions.csv", index=False)

    style()
    cols = min(3, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 2.5 * rows), squeeze=False)
    for ax, (source, target, classes, cm) in zip(axes.ravel(), panels):
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j]:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6,
                            color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right", fontsize=6)
        ax.set_yticks(range(len(classes)), classes, fontsize=6)
        ax.grid(False)
        ax.set_title(f"{NAME.get(source, source)} → {NAME.get(target, target)}", loc="left", fontsize=7)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_transfer_confusion.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(summary.round(3).to_string(index=False))
    print(pd.DataFrame(confusion_rows).query("scope == 'selected'").round(3).to_string(index=False))


def _error_sheet(z, y, pred, classes, path, per_class, seed):
    rng = np.random.default_rng(seed)
    picks = []
    for i in range(len(classes)):
        wrong = np.flatnonzero((y == i) & (pred != i))
        if len(wrong):
            picks.extend(rng.choice(wrong, size=min(per_class, len(wrong)), replace=False).tolist())
    if not picks:
        return
    tile, cols = 200, 6
    sheet = Image.new("RGB", (tile * cols, (tile + 18) * int(np.ceil(len(picks) / cols))), "white")
    draw = ImageDraw.Draw(sheet)
    for n, idx in enumerate(picks):
        with Image.open(str(z["paths"][idx])) as image:
            image = image.convert("RGB")
        image.thumbnail((tile - 6, tile - 6))
        x, yy = (n % cols) * tile, (n // cols) * (tile + 18)
        sheet.paste(image, (x, yy))
        draw.text((x + 2, yy + tile - 2), f"{classes[y[idx]]} -> {classes[pred[idx]]}", fill=(40, 40, 40))
    sheet.save(path, quality=90)


if __name__ == "__main__":
    main()
