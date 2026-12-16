"""Numbered review sheets for a random sample of automatic leaf masks (mask quality check).

Each tile shows the test image with the mask tinted and its outline in yellow, labelled with a
number; mask_qc_sample.csv maps the numbers to sample ids, for recording a verdict per mask
(good / minor / bad). Writes under <masks-dir>/<dataset>/qc_review/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load_manifest, open_image  # noqa: E402


def overlay(image: Image.Image, mask: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB").resize((size, size))
    m = mask.convert("L").resize((size, size), Image.NEAREST)
    tint = Image.new("RGB", (size, size), (180, 0, 200))
    out = Image.composite(Image.blend(image, tint, 0.45), image, m)
    edge = m.filter(ImageFilter.FIND_EDGES).point(lambda v: 255 if v > 0 else 0)
    out.paste((255, 230, 0), mask=edge)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="tea_leaf_disease")
    parser.add_argument("--masks-dir", type=Path, default=Path("audits/tau8/xai_masks"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--per-sheet", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--tile", type=int, default=300)
    args = parser.parse_args()

    masks = pd.read_csv(args.masks_dir / args.dataset / "mask_manifest.csv")
    manifest = load_manifest(args.manifest_dir / f"{args.dataset}.csv", verify_paths=False)
    paths = dict(zip(manifest["sample_id"], manifest["path"]))
    sample = masks.sample(n=min(args.n, len(masks)), random_state=args.seed).reset_index(drop=True)
    sample.insert(0, "qc_id", range(1, len(sample) + 1))
    out = args.masks_dir / args.dataset / "qc_review"
    out.mkdir(parents=True, exist_ok=True)
    sample["verdict"] = ""
    sample.to_csv(out / "mask_qc_sample.csv", index=False)

    cols, t = 4, args.tile
    for s in range(0, len(sample), args.per_sheet):
        chunk = sample.iloc[s:s + args.per_sheet]
        rows = int(np.ceil(len(chunk) / cols))
        sheet = Image.new("RGB", (cols * t, rows * (t + 22)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, row in enumerate(chunk.itertuples()):
            with open_image(paths[row.sample_id]) as image, Image.open(row.mask_path) as mask:
                tile = overlay(image, mask, t)
            x, y = (k % cols) * t, (k // cols) * (t + 22)
            sheet.paste(tile, (x, y + 22))
            draw.text((x + 6, y + 4), f"#{row.qc_id}", fill="black")
        sheet.save(out / f"qc_sheet_{s // args.per_sheet + 1:02d}.png")
    print(f"wrote {len(sample)} masks in {int(np.ceil(len(sample) / args.per_sheet))} sheets to {out}")


if __name__ == "__main__":
    main()
