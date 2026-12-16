"""Automatic leaf masks for test images photographed on a plain background.

Used by xai.py (``--mask-manifest``) to measure how much Grad-CAM++ energy
falls on the leaf rather than the background. Masks are produced only for
images whose border is a plain, bright, low-saturation background; field
photographs with natural backgrounds are skipped rather than segmented badly.

Images whose mask touches the image border (cut-off leaf, shadow leak, field
scene) are skipped as well. Segmentation: the leaf is the pixels that are clearly more saturated or darker
than the background, estimated from the image border; the result is cleaned by
keeping the largest connected component and filling holes. A quality-control
sheet of random overlays is written for visual review, and masks covering
less than 3% or more than 90% of the image are rejected.

Reads data/manifests/; writes masks and a manifest under audits/xai_masks/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import open_image  # model inputs come from the shared image cache

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = WORKSPACE_ROOT / "audits" / "xai_masks"
WORK_SIZE = 384  # segmentation resolution; masks are resized back to the original size


def _hsv(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("HSV"), dtype=np.float32) / 255.0


def plain_background(hsv: np.ndarray, border: int = 12) -> bool:
    """True when the image border looks like a plain, bright, low-saturation background."""
    ring = np.concatenate([hsv[:border].reshape(-1, 3), hsv[-border:].reshape(-1, 3),
                           hsv[:, :border].reshape(-1, 3), hsv[:, -border:].reshape(-1, 3)])
    s, v = ring[:, 1], ring[:, 2]
    return bool(np.median(v) > 0.55 and np.median(s) < 0.30 and np.std(v) < 0.18)


def leaf_mask(image: Image.Image) -> np.ndarray | None:
    from scipy import ndimage

    w, h = image.size
    scale = WORK_SIZE / max(w, h)
    small = image.convert("RGB").resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
    full_hsv = _hsv(small)
    # Some datasets pad photographs to a square with uniform bars. Trim them, or
    # the bars pass for a plain background and hide cut-off leaves and leaks.
    top, bottom, left, right = _content_box(full_hsv)
    hsv = full_hsv[top:bottom, left:right]
    if hsv.shape[0] < 32 or hsv.shape[1] < 32 or not plain_background(hsv):
        return None
    border = np.concatenate([hsv[:12].reshape(-1, 3), hsv[-12:].reshape(-1, 3),
                             hsv[:, :12].reshape(-1, 3), hsv[:, -12:].reshape(-1, 3)])
    s_bg, v_bg = np.median(border[:, 1]), np.median(border[:, 2])
    s_sd, v_sd = border[:, 1].std() + 0.02, border[:, 2].std() + 0.02
    # Leaf pixels are green, yellow or brown with some saturation, or markedly
    # darker than the background. Hue separates leaves from the white, grey and
    # lavender backgrounds better than saturation alone.
    hue, sat = hsv[..., 0], hsv[..., 1]
    leaf_hue = (hue >= 0.02) & (hue <= 0.50) & (sat > max(0.10, s_bg + 2 * s_sd))
    mask = leaf_hue | ((v_bg - hsv[..., 2]) / v_sd > 4.0)
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    largest = labels == (np.argmax(np.bincount(labels.ravel())[1:]) + 1)
    largest = ndimage.binary_fill_holes(ndimage.binary_closing(largest, iterations=3))
    # A leaf mask that runs into the image border usually means the leaf is cut
    # off, the mask leaked into a shadow, or the photo is a field scene; reject.
    ring = np.concatenate([largest[:3].ravel(), largest[-3:].ravel(), largest[:, :3].ravel(), largest[:, -3:].ravel()])
    if ring.mean() > 0.01:
        return None
    placed = np.zeros(full_hsv.shape[:2], dtype=bool)
    placed[top:bottom, left:right] = largest
    full = Image.fromarray((placed * 255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)
    return np.asarray(full) > 0


def _content_box(hsv: np.ndarray, tol: float = 0.012):
    """Bounds of the image content after removing uniform padding bars on any side."""
    def uniform(line):
        return line[..., 1].std() < tol and line[..., 2].std() < tol

    top, bottom, left, right = 0, hsv.shape[0], 0, hsv.shape[1]
    while top < bottom - 1 and uniform(hsv[top, left:right]):
        top += 1
    while bottom - 1 > top and uniform(hsv[bottom - 1, left:right]):
        bottom -= 1
    while left < right - 1 and uniform(hsv[top:bottom, left]):
        left += 1
    while right - 1 > left and uniform(hsv[top:bottom, right - 1]):
        right -= 1
    return top, bottom, left, right


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["tea_leaf_disease", "tealeafbd", "sri_lankan"])
    parser.add_argument("--limit", type=int, help="Only the first N test images per dataset (smoke test)")
    parser.add_argument("--qc-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    from data import load_manifest

    for dataset in args.datasets:
        manifest = load_manifest(WORKSPACE_ROOT / "data" / "manifests" / f"{dataset}.csv", verify_paths=False)
        test = manifest[manifest["include"] & (manifest["split"] == "test") & ~manifest["is_augmented"]]
        test = test.sort_values("sample_id")
        if args.limit:
            test = test.head(args.limit)
        out = args.output_dir / dataset
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for row in test.itertuples():
            with open_image(row.path) as image:
                image = image.convert("RGB")
                mask = leaf_mask(image)
            status, area = "skipped_background_or_border", None
            if mask is not None:
                area = float(mask.mean())
                status = "ok" if 0.03 <= area <= 0.90 else "rejected_area"
            mask_path = ""
            if status == "ok":
                mask_path = str(out / f"{row.sample_id.replace(':', '_')}.png")
                Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)
            rows.append({"sample_id": row.sample_id, "label": row.label, "path": row.path,
                         "mask_path": mask_path, "status": status, "leaf_area_fraction": area})
        frame = pd.DataFrame(rows)
        frame.to_csv(out / "mask_status.csv", index=False)
        frame[frame["status"] == "ok"][["sample_id", "mask_path"]].to_csv(out / "mask_manifest.csv", index=False)
        _qc_sheet(frame[frame["status"] == "ok"], out / "qc_sheet.png", args.qc_samples, args.seed)
        print(dataset, frame["status"].value_counts().to_dict())


def _qc_sheet(frame: pd.DataFrame, path: Path, n: int, seed: int) -> None:
    if frame.empty:
        return
    picks = frame.sample(min(n, len(frame)), random_state=seed)
    tile, cols = 160, 6
    rows = int(np.ceil(len(picks) / cols))
    sheet = Image.new("RGB", (tile * cols, tile * rows), "white")
    for i, row in enumerate(picks.itertuples()):
        with open_image(row.path) as image:
            image = image.convert("RGB")
        mask = Image.open(row.mask_path).convert("L").resize(image.size)
        overlay = Image.composite(Image.new("RGB", image.size, (255, 0, 255)), image, mask.point(lambda v: 90 if v else 0))
        edge = mask.filter(__import__("PIL.ImageFilter", fromlist=["FIND_EDGES"]).FIND_EDGES)
        overlay.paste((255, 255, 0), mask=edge)
        overlay.thumbnail((tile - 4, tile - 4))
        sheet.paste(overlay, ((i % cols) * tile, (i // cols) * tile))
    sheet.save(path)


if __name__ == "__main__":
    main()
