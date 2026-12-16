"""Pre-resized image cache for training and evaluation (speed only).

Models see crops of at most 224 px, resized from a shorter side of at most
round(224 * 1.14) = 255 px, but TeaLeafBD originals average 1.7 MP and are
decoded in full on every epoch. This tool writes each image once with its
shorter side reduced to --short-side (default 512, i.e. at least twice the
largest pre-crop size), so decoding no longer dominates training time.

The cached pixels reproduce what the loader in data.py sees: ``Image.open`` +
``convert("RGB")``, no EXIF transpose. Images whose shorter side is already
<= --short-side are stored unchanged. Resizing uses PIL Lanczos (antialiased);
files are PNG, so there is no second lossy compression. The cache is keyed by
the SHA-256 recorded in the manifests (the digest of the original file), so it
is independent of splits and valid for the initial and the final manifests.

Outputs under data/image_cache/s<short-side>/:
  <sha[:2]>/<sha>.png   cached images
  index.csv             sha256, source path, original and cached size
  paths.csv             every manifest path -> sha256 (used by data.open_image)

Only reads the originals and manifests; never writes to runs/, data/manifests/
or config.py. CPU-only; --workers limits the load on a machine that is training.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import load_manifest

STUDY = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
EXTERNAL = ["tea_sickness_kenya", "tealeafdiseasebd"]


def cache_path(cache_dir: Path, sha256: str) -> Path:
    return cache_dir / sha256[:2] / f"{sha256}.png"


def _one(job: tuple[str, str, str, int]) -> dict:
    sha, source, target, short_side = job
    out = Path(target)
    with Image.open(source) as image:
        image = image.convert("RGB")
        width, height = image.size
        if min(width, height) > short_side:
            scale = short_side / min(width, height)
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = image.resize(size, Image.Resampling.LANCZOS)
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.png")
            image.save(tmp, format="PNG", compress_level=1)
            tmp.replace(out)
        return {"sha256": sha, "source": source, "orig_width": width, "orig_height": height,
                "cached_width": image.size[0], "cached_height": image.size[1]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--short-side", type=int, default=512)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--datasets", nargs="+", default=STUDY + EXTERNAL)
    args = parser.parse_args()
    cache_dir = ROOT / "data" / "image_cache" / f"s{args.short_side}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for dataset in args.datasets:
        folder = "external_manifests" if dataset in EXTERNAL else "manifests"
        manifest = load_manifest(ROOT / "data" / folder / f"{dataset}.csv", verify_paths=False)
        rows.append(manifest[["sha256", "path"]])
    all_paths = pd.concat(rows).drop_duplicates("path").reset_index(drop=True)
    files = all_paths.drop_duplicates("sha256").reset_index(drop=True)
    index_path = cache_dir / "index.csv"
    done = pd.read_csv(index_path) if index_path.exists() else pd.DataFrame(columns=["sha256"])
    todo = files[~files["sha256"].isin(set(done["sha256"]))]
    print(f"{len(files)} unique images, {len(todo)} to cache -> {cache_dir}", flush=True)

    jobs = [(r.sha256, r.path, str(cache_path(cache_dir, r.sha256)), args.short_side) for r in todo.itertuples()]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(_one, jobs, chunksize=32), start=1):
            results.append(result)
            if i % 2000 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    index = pd.concat([done, pd.DataFrame(results)], ignore_index=True).drop_duplicates("sha256")
    index.to_csv(index_path, index=False)
    # Every manifest path (exact duplicates share one cached file), read by data.open_image.
    paths_csv = cache_dir / "paths.csv"
    known = pd.read_csv(paths_csv) if paths_csv.exists() else pd.DataFrame(columns=["path", "sha256"])
    pd.concat([known, all_paths[["path", "sha256"]]]).drop_duplicates("path").to_csv(paths_csv, index=False)
    shrunk = (index["cached_width"] != index["orig_width"]).sum()
    print(f"index: {len(index)} images ({shrunk} downsized) -> {index_path}")


if __name__ == "__main__":
    main()
