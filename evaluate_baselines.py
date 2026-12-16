"""Evaluate one validation-selected seed per baseline after proposed-model lock."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_final import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path,
                        help="Existing proposed-model selection file; acts as the test-unlock record")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--final-dir", type=Path, default=Path("runs/final"))
    parser.add_argument("--output-root", type=Path, default=Path("runs/test_evaluation"))
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if not args.selection.exists():
        raise FileNotFoundError(args.selection)

    for path in args.final_dir.rglob("all_seeds.json"):
        runs = json.loads(path.read_text(encoding="utf-8"))
        if not runs or runs[0]["model_spec"].get("role") != "baseline":
            continue
        best = sorted(
            runs,
            key=lambda run: (-run["val_metrics"]["macro_f1"], run["val_metrics"]["ece"], run["seed"]),
        )[0]
        evaluate_checkpoint(
            Path(best["checkpoint"]), args.manifest, args.output_root,
            Path(best["validation_predictions"]), args.selection, args.n_bootstrap,
        )


if __name__ == "__main__":
    main()
