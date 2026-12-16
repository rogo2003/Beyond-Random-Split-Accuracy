"""Pareto-front and objective-normalization utilities."""
from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import pandas as pd


def drop_build_failed(frame: pd.DataFrame) -> pd.DataFrame:
    """Exclude rows whose genotype evaluation raised (`build_failed=True`)."""
    if "build_failed" not in frame:
        return frame
    return frame[~frame["build_failed"].astype(bool)]


def non_dominated_mask(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.ndim != 2:
        raise ValueError("F must be a two-dimensional objective matrix")
    mask = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        if np.any(np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)):
            mask[i] = False
    return mask


def aggregate_repeated_evaluations(
    history: pd.DataFrame,
    objective_cols: Sequence[str],
    id_col: str = "genotype_id",
) -> pd.DataFrame:
    """Use medians, not the optimistic best repeat, for repeated configurations."""
    if history.empty:
        return history.copy()
    objective_cols = list(objective_cols)
    numeric = objective_cols + [c for c in ("proxy_macro_f1_median", "proxy_macro_f1_std") if c in history]
    first_cols = [c for c in history.columns if c not in numeric and c != id_col]
    aggregations = {c: "median" for c in numeric}
    aggregations.update({c: "first" for c in first_cols})
    return history.groupby(id_col, as_index=False).agg(aggregations)


def extract_pareto_front(
    history_df: pd.DataFrame,
    objective_cols: Sequence[str],
    id_col: str = "genotype_id",
    aggregate: str = "median",
) -> pd.DataFrame:
    objective_cols = list(objective_cols)
    if history_df.empty:
        return history_df.copy()
    if aggregate == "median":
        candidates = aggregate_repeated_evaluations(history_df, objective_cols, id_col)
    elif aggregate == "first":
        candidates = history_df.drop_duplicates(id_col, keep="first").copy()
    else:
        raise ValueError("aggregate must be 'median' or 'first'")
    valid = np.all(np.isfinite(candidates[objective_cols].to_numpy(dtype=float)), axis=1)
    candidates = candidates.loc[valid].reset_index(drop=True)
    mask = non_dominated_mask(candidates[objective_cols].to_numpy(dtype=float))
    return candidates.loc[mask].sort_values(objective_cols).reset_index(drop=True)


def normalize_objectives(
    frame: pd.DataFrame,
    objective_cols: Sequence[str],
    bounds: Dict[str, Tuple[float, float]],
    clip: bool = True,
) -> np.ndarray:
    values = []
    for name in objective_cols:
        if name not in bounds:
            raise KeyError(f"No fixed normalization bounds for objective {name!r}")
        lo, hi = bounds[name]
        if hi <= lo:
            raise ValueError(f"Invalid bounds for {name}: {(lo, hi)}")
        column = (frame[name].to_numpy(dtype=float) - lo) / (hi - lo)
        values.append(np.clip(column, 0.0, 1.0) if clip else column)
    return np.column_stack(values)
