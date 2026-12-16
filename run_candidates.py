"""Full-train every unique model listed in a Pareto/proxy-validation CSV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from config import FINAL
from model_spec import ModelSpec
from train_final import train_spec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--role", choices=["searched", "proxy_validation"], default="searched")
    parser.add_argument("--seeds", nargs="*", type=int, default=list(FINAL.seeds))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retrain-existing", action="store_true")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--shard", type=int, default=0,
                        help="Index of this worker when --num-shards > 1 (parallel GPU jobs).")
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    frame = pd.read_csv(args.candidates).drop_duplicates("genotype_id")
    if args.limit is not None:
        frame = frame.head(args.limit)
    # Each shard trains a disjoint set of configurations, so parallel jobs never
    # write the same run directory.
    frame = frame.iloc[args.shard::args.num_shards]
    for _, row in frame.iterrows():
        spec = ModelSpec(str(row["backbone"]), int(row["resolution"]), float(row["dropout"]), args.role)
        own_result = args.output_root / spec.model_id() / "all_seeds.json"
        searched_result = args.output_root / spec.configuration_id() / "all_seeds.json"
        existing = [own_result] + ([searched_result] if args.role == "proxy_validation" else [])
        # Skip only when an existing result already covers every requested seed;
        # a partial result (e.g. from a single-seed test run) must be completed,
        # or selection would compare a 1-seed "median" against 5-seed medians.
        if not args.retrain_existing and any(_covers_seeds(path, args.seeds) for path in existing):
            print(f"[skip] Existing full-training result for {spec.configuration_id()}")
            continue
        train_spec(spec, args.manifest, args.seeds, args.output_root)


def _covers_seeds(all_seeds_json: Path, seeds) -> bool:
    if not all_seeds_json.exists():
        return False
    recorded = {int(run["seed"]) for run in json.loads(all_seeds_json.read_text(encoding="utf-8"))}
    return set(int(seed) for seed in seeds) <= recorded


if __name__ == "__main__":
    main()
