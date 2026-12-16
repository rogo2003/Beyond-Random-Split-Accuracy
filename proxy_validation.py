"""Select an unbiased spread of configurations for proxy-fidelity validation."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pareto import drop_build_failed


def select_candidates(history_path: Path, output_path: Path, n_candidates: int, seed: int) -> pd.DataFrame:
    history = pd.read_csv(history_path)
    required = {"genotype_id", "proxy_macro_f1_median", "flops_m", "backbone", "resolution", "dropout"}
    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"Search history lacks columns: {sorted(missing)}")
    history = drop_build_failed(history)
    history = history.sort_values("evaluation_index" if "evaluation_index" in history else "genotype_id")
    history = history.drop_duplicates("genotype_id", keep="first").copy()
    if n_candidates > len(history):
        raise ValueError(f"Requested {n_candidates} candidates from only {len(history)} unique evaluations")

    # Two-dimensional stratification prevents evaluating only Pareto winners.
    history["performance_bin"] = pd.qcut(
        history["proxy_macro_f1_median"], q=min(4, history["proxy_macro_f1_median"].nunique()),
        labels=False, duplicates="drop",
    )
    history["complexity_bin"] = pd.qcut(
        history["flops_m"], q=min(3, history["flops_m"].nunique()),
        labels=False, duplicates="drop",
    )
    rng = np.random.default_rng(seed)
    selected_indices = []
    groups = list(history.groupby(["performance_bin", "complexity_bin"], dropna=False))
    while len(selected_indices) < n_candidates:
        made_progress = False
        for _, group in groups:
            remaining = [idx for idx in group.index if idx not in selected_indices]
            if remaining and len(selected_indices) < n_candidates:
                selected_indices.append(int(rng.choice(remaining)))
                made_progress = True
        if not made_progress:
            break
    if len(selected_indices) < n_candidates:
        remaining = [idx for idx in history.index if idx not in selected_indices]
        selected_indices.extend(rng.choice(remaining, size=n_candidates - len(selected_indices), replace=False).tolist())

    selected = history.loc[selected_indices].sort_values(["performance_bin", "complexity_bin"]).copy()
    selected["selection_purpose"] = "unbiased_proxy_fidelity"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output_path, index=False)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-history", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/proxy_validation/candidates.csv"))
    parser.add_argument("--n-candidates", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    selected = select_candidates(args.search_history, args.output, args.n_candidates, args.seed)
    print(selected[["genotype_id", "proxy_macro_f1_median", "flops_m"]].to_string(index=False))


if __name__ == "__main__":
    main()
