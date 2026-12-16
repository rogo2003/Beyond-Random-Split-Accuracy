"""Freeze the proposed model and seed using validation/resource evidence only."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import FINAL


def load_all_seeds_runs(results_dir: Path, role: str | None = None) -> pd.DataFrame:
    """Flatten every ``all_seeds.json`` under `results_dir` into one row per (model, seed).

    Columns: model_id, configuration_id, seed, role, backbone, resolution,
    dropout, val_macro_f1, val_balanced_accuracy, val_accuracy, val_ece,
    params_m, flops_m, checkpoint_size_mb, checkpoint, validation_predictions.

    Pass `role` to keep only runs with that role. Baseline and searched runs
    can share a `configuration_id` when their backbone/resolution/dropout
    happen to coincide (this repo's own baseline registry overlaps the search
    space); without filtering, code that groups by configuration_id/genotype_id
    downstream would silently blend unrelated runs together.
    """
    rows = []
    for path in results_dir.rglob("all_seeds.json"):
        for run in json.loads(path.read_text(encoding="utf-8")):
            metrics = run["val_metrics"]
            spec = run["model_spec"]
            rows.append({
                "model_id": run["model_id"], "configuration_id": run.get("configuration_id", spec.get("configuration_id", run["model_id"])), "seed": run["seed"],
                "role": spec.get("role", "searched"),
                "backbone": spec["backbone"], "resolution": spec["resolution"],
                "dropout": spec.get("dropout", 0.0),
                "val_macro_f1": metrics["macro_f1"],
                "val_balanced_accuracy": metrics["balanced_accuracy"],
                "val_accuracy": metrics["accuracy"],
                "val_ece": metrics["ece"],
                "params_m": run["params_m"], "flops_m": run["flops_m"],
                "checkpoint_size_mb": run["checkpoint_size_mb"],
                "checkpoint": run["checkpoint"],
                "validation_predictions": run["validation_predictions"],
            })
    columns = [
        "model_id", "configuration_id", "seed", "role", "backbone", "resolution", "dropout",
        "val_macro_f1", "val_balanced_accuracy", "val_accuracy", "val_ece",
        "params_m", "flops_m", "checkpoint_size_mb", "checkpoint", "validation_predictions",
    ]
    # Always return the declared columns, even with zero rows, so callers can
    # filter/merge on them (e.g. `frame["configuration_id"]`) without a
    # `KeyError` when no matching runs exist.
    frame = pd.DataFrame(rows, columns=columns)
    if role is not None and not frame.empty:
        frame = frame[frame["role"] == role].copy()
    return frame


def _load_runs(results_dir: Path) -> pd.DataFrame:
    frame = load_all_seeds_runs(results_dir)
    if frame.empty:
        raise FileNotFoundError(f"No all_seeds.json files under {results_dir}")
    return frame


def select(
    results_dir: Path,
    output: Path,
    candidate_csv: Path | None = None,
    edge_csv: Path | None = None,
    max_params_m: float = FINAL.max_params_m,
    max_flops_m: float = FINAL.max_flops_m,
    max_model_size_mb: float = FINAL.max_model_size_mb,
    max_latency_ms: float | None = None,
) -> dict:
    runs = _load_runs(results_dir)
    runs = runs[runs["role"] == "searched"].copy()
    if candidate_csv:
        candidates = pd.read_csv(candidate_csv)
        id_col = "genotype_id" if "genotype_id" in candidates else "model_id"
        runs = runs[runs["model_id"].isin(candidates[id_col])]
    if runs.empty:
        raise ValueError("No searched candidate runs remain after filtering")

    aggregate = runs.groupby("model_id").agg(
        configuration_id=("configuration_id", "first"), role=("role", "first"), backbone=("backbone", "first"),
        resolution=("resolution", "first"), dropout=("dropout", "first"),
        val_macro_f1_median=("val_macro_f1", "median"),
        val_macro_f1_mean=("val_macro_f1", "mean"),
        val_macro_f1_std=("val_macro_f1", "std"),
        val_balanced_accuracy_median=("val_balanced_accuracy", "median"),
        val_ece_median=("val_ece", "median"),
        params_m=("params_m", "median"), flops_m=("flops_m", "median"),
        checkpoint_size_mb=("checkpoint_size_mb", "median"), n_seeds=("seed", "nunique"),
    ).reset_index()

    if edge_csv:
        edge = pd.read_csv(edge_csv)
        latency_col = next((c for c in ("inference_p50_ms", "latency_ms_median", "latency_ms") if c in edge), None)
        if latency_col:
            edge_summary = edge.groupby("model_id")[latency_col].median().rename("latency_ms").reset_index()
            aggregate = aggregate.merge(edge_summary, on="model_id", how="left")

    eligible = (
        (aggregate["params_m"] <= max_params_m)
        & (aggregate["flops_m"] <= max_flops_m)
        & (aggregate["checkpoint_size_mb"] <= max_model_size_mb)
    )
    if max_latency_ms is not None:
        if "latency_ms" not in aggregate:
            raise ValueError("A latency constraint requires --edge-csv with a recognized latency column")
        eligible &= aggregate["latency_ms"].notna() & (aggregate["latency_ms"] <= max_latency_ms)
    aggregate["eligible"] = eligible
    eligible_table = aggregate[eligible].copy()
    if eligible_table.empty:
        raise ValueError("No candidate satisfies the predeclared resource constraints")

    # Fixed decision rule: highest median validation macro-F1, then lower FLOPs,
    # lower parameter count, and lower validation ECE.
    eligible_table = eligible_table.sort_values(
        ["val_macro_f1_median", "flops_m", "params_m", "val_ece_median"],
        ascending=[False, True, True, True],
    )
    selected_model = eligible_table.iloc[0]
    seed_runs = runs[runs["model_id"] == selected_model["model_id"]].sort_values(
        ["val_macro_f1", "val_ece", "seed"], ascending=[False, True, True]
    )
    selected_seed = seed_runs.iloc[0]

    output.parent.mkdir(parents=True, exist_ok=True)
    table_path = output.with_suffix(".candidates.csv")
    aggregate.sort_values(["eligible", "val_macro_f1_median"], ascending=[False, False]).to_csv(table_path, index=False)
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_data": "validation metrics and resource metrics only; test labels/results not used",
        "selection_rule": "highest median validation macro-F1 among eligible models; ties: lower FLOPs, params, ECE",
        "constraints": {
            "max_params_m": max_params_m, "max_flops_m": max_flops_m,
            "max_model_size_mb": max_model_size_mb, "max_latency_ms": max_latency_ms,
        },
        "selected_model_id": str(selected_model["model_id"]),
        "selected_seed": int(selected_seed["seed"]),
        "selected_checkpoint": str(selected_seed["checkpoint"]),
        "selected_validation_predictions": str(selected_seed["validation_predictions"]),
        "all_seeds": [int(s) for s in seed_runs["seed"].tolist()],
        "all_checkpoints": [str(c) for c in seed_runs["checkpoint"].tolist()],
        "all_validation_predictions": [str(v) for v in seed_runs["validation_predictions"].tolist()],
        "selected_model_summary": selected_model.to_dict(),
        "candidate_table": str(table_path),
    }
    payload = json.dumps(record, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    record["selection_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    output.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=FINAL.checkpoint_dir)
    parser.add_argument("--output", type=Path, default=FINAL.selection_dir / "selection.json")
    parser.add_argument("--candidate-csv", type=Path)
    parser.add_argument("--edge-csv", type=Path)
    parser.add_argument("--max-params-m", type=float, default=FINAL.max_params_m)
    parser.add_argument("--max-flops-m", type=float, default=FINAL.max_flops_m)
    parser.add_argument("--max-model-size-mb", type=float, default=FINAL.max_model_size_mb)
    parser.add_argument("--max-latency-ms", type=float)
    args = parser.parse_args()
    record = select(
        args.results_dir, args.output, args.candidate_csv, args.edge_csv,
        args.max_params_m, args.max_flops_m, args.max_model_size_mb, args.max_latency_ms,
    )
    print(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
