"""Sweep near-duplicate Hamming radii against each dataset manifest and report
how many resulting duplicate clusters span more than one train/val/test split.

Re-uses each manifest's existing dhash64/group_id columns (no re-hashing of
images). Union-find is seeded from the manifest's existing group_id (the
exact-sha256/original_id/production-hamming-threshold clustering that
actually determined the splits), then unioned further with any additional
pair found within each tested radius. A "leaking" cluster is one whose
members ended up in more than one split -- i.e. a near-duplicate the
production threshold (DATA.near_duplicate_hamming, see config.py) was too
strict to catch.

Read-only: does not modify manifests, config, or any run directory other
than writing its own output CSV.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import BKTree, load_manifest
from config import DATA

DEFAULT_DATASETS = {
    "tea_leaf_disease": "data/manifests/tea_leaf_disease.csv",
    "sri_lankan": "data/manifests/sri_lankan.csv",
    "tealeafbd": "data/manifests/tealeafbd.csv",
}
DEFAULT_RADII = [0, 2, 4, 6, 8, 10, 12]


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def sweep_dataset(name: str, manifest_path: Path, radii) -> list[dict]:
    df = load_manifest(manifest_path, verify_paths=False)
    df = df[df["include"] & ~df["is_augmented"]].reset_index(drop=True)
    df["dhash64"] = df["dhash64"].apply(int)
    n_total = len(df)
    n_test = int((df["split"] == "test").sum())

    rows = []
    for radius in radii:
        uf = _UnionFind(len(df))
        gid_to_first: dict[str, int] = {}
        for idx, gid in enumerate(df["group_id"]):
            if gid in gid_to_first:
                uf.union(gid_to_first[gid], idx)
            else:
                gid_to_first[gid] = idx

        cross_class_pairs = 0
        if radius > 0:
            tree = BKTree()
            for idx in df.index:
                value = int(df.at[idx, "dhash64"])
                for other in tree.query(value, radius):
                    if df.at[idx, "label"] != df.at[other, "label"]:
                        cross_class_pairs += 1
                    uf.union(idx, other)
                tree.add(value, idx)

        clusters: dict[int, list[int]] = {}
        for idx in df.index:
            clusters.setdefault(uf.find(idx), []).append(idx)

        leaking_clusters = 0
        leaking_images: set[int] = set()
        leaking_test_images: set[int] = set()
        for members in clusters.values():
            if len(members) < 2:
                continue
            if df.loc[members, "split"].nunique() > 1:
                leaking_clusters += 1
                leaking_images.update(members)
                leaking_test_images.update(m for m in members if df.at[m, "split"] == "test")

        rows.append({
            "dataset": name,
            "radius": radius,
            "n_raw_images": n_total,
            "n_test_images": n_test,
            "n_clusters": len(clusters),
            "n_multi_member_clusters": sum(1 for m in clusters.values() if len(m) > 1),
            "n_cross_class_pairs": cross_class_pairs,
            "n_leaking_clusters": leaking_clusters,
            "n_images_in_leaking_clusters": len(leaking_images),
            "n_test_images_in_leaking_clusters": len(leaking_test_images),
            "pct_test_images_affected": round(100 * len(leaking_test_images) / n_test, 2) if n_test else 0.0,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS.keys()),
                         help="Dataset keys to sweep (must have a manifest under data/manifests/).")
    parser.add_argument("--radii", nargs="+", type=int, default=DEFAULT_RADII)
    parser.add_argument("--output", type=Path, default=DATA.reports_dir / "near_duplicate_radius_sweep.csv")
    args = parser.parse_args()

    all_rows = []
    for name in args.datasets:
        manifest_path = Path(DEFAULT_DATASETS.get(name, f"data/manifests/{name}.csv"))
        all_rows.extend(sweep_dataset(name, manifest_path, args.radii))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
