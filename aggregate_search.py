"""Aggregate multi-seed search runs and quantify NSGA-II versus random search."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import SEARCH
from pareto import aggregate_repeated_evaluations, drop_build_failed, extract_pareto_front


def aggregate(root: Path, output: Path) -> dict:
    histories = []
    for path in sorted((root / "nsga2").glob("seed_*/full_search_history.csv")):
        frame = pd.read_csv(path)
        frame["run_dir"] = str(path.parent)
        histories.append(frame)
    if not histories:
        raise FileNotFoundError(f"No NSGA-II histories under {root}")
    combined = pd.concat(histories, ignore_index=True)
    combined.to_csv(output / "nsga2_all_runs_history.csv", index=False)
    # Build-failed evaluations carry finite penalty objective values (not
    # NaN), so they survive extract_pareto_front's isfinite filter unless
    # explicitly dropped here -- otherwise a genotype that fails on one seed
    # and succeeds on another gets its median objectives pulled toward the
    # penalty, and failed genotypes inflate n_unique_configurations.
    valid = drop_build_failed(combined)
    consolidated = aggregate_repeated_evaluations(valid, SEARCH.objectives, "genotype_id")
    consolidated.to_csv(output / "nsga2_consolidated_candidates.csv", index=False)
    # `consolidated` is already one row per genotype_id, median-aggregated;
    # aggregate="first" reuses it directly instead of re-running the same
    # groupby-median pass a second time over every raw row.
    front = extract_pareto_front(consolidated, SEARCH.objectives, "genotype_id", aggregate="first")
    front.to_csv(output / "nsga2_consolidated_pareto.csv", index=False)

    comparison_path = root / "search_comparison.csv"
    comparison = pd.read_csv(comparison_path)
    pivot = comparison.pivot(index="search_seed", columns="algorithm", values="final_normalized_hypervolume").dropna()
    if {"nsga2", "random"}.issubset(pivot.columns) and len(pivot) >= 5:
        test = wilcoxon(pivot["nsga2"], pivot["random"], alternative="greater")
        statistical = {
            "n_paired_runs": int(len(pivot)),
            "mean_hv_nsga2": float(pivot["nsga2"].mean()),
            "mean_hv_random": float(pivot["random"].mean()),
            "mean_paired_difference": float((pivot["nsga2"] - pivot["random"]).mean()),
            "wilcoxon_statistic": float(test.statistic),
            "wilcoxon_one_sided_p": float(test.pvalue),
        }
    else:
        statistical = {"warning": "At least five paired NSGA-II/random seeds are required"}
    report = {
        "n_search_runs": len(histories),
        "n_unique_configurations": int(valid["genotype_id"].nunique()),
        "consolidated_pareto_size": int(len(front)),
        "search_algorithm_comparison": statistical,
    }
    (output / "aggregate_search_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/search/aggregate"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(aggregate(args.search_root, args.output), indent=2))


if __name__ == "__main__":
    main()
