"""Train external and stock lightweight baselines under the identical protocol."""
from __future__ import annotations

import argparse
from pathlib import Path

from config import FINAL
from model_spec import ModelSpec
from train_final import train_spec

DEFAULT_BASELINE_BACKBONES = [
    "resnet18", "mobilenet_v2", "mobilenetv3_large_100", "tf_efficientnet_lite0",
    "shufflenet_v2_x0_5", "ghostnet_100", "mobilevit_xxs",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--backbone")
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seeds", nargs="*", type=int, default=list(FINAL.seeds))
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--shard", type=int, default=0,
                        help="Index of this worker when --num-shards > 1 (parallel GPU jobs).")
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    backbones = [args.backbone] if args.backbone else DEFAULT_BASELINE_BACKBONES
    specs = [ModelSpec(backbone, args.resolution, args.dropout, "baseline") for backbone in backbones]
    for spec in specs[args.shard::args.num_shards]:
        train_spec(spec, args.manifest, args.seeds, args.output_root)


if __name__ == "__main__":
    main()
