"""Secondary analyses run after the test split has been unlocked.

None of these analyses changes the locked selection or the primary results;
they are reported as secondary evidence.

``equivalence``  Two one-sided tests (TOST) for equivalence in test macro-F1
                 between the selected model and each baseline, from a paired
                 bootstrap of the difference (selected minus baseline). The
                 models are equivalent at level alpha when the (1 - 2 alpha)
                 percentile interval lies inside (-delta, +delta).
``seeds``        Test metrics of all 5 training seeds of the selected model and
                 of every baseline (inference only), summarized as mean and SD.
``calibration``  Whether temperature scaling was identifiable: validation
                 errors per evaluated checkpoint and whether the fitted
                 temperature lies at a search bound.
``pretraining``  Sensitivity of the search and the proxy-fidelity audit to the
                 two backbones without ImageNet weights: their presence on the
                 Pareto fronts and the rank correlations with them excluded.

Reads runs/ and data/manifests/ only; writes under audits/secondary/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
OUTPUT_DIR = WORKSPACE_ROOT / "audits" / "secondary"
# Backbones for which timm publishes no ImageNet weights; build_from_spec
# falls back to random initialization for these.
RANDOM_INIT_BACKBONES = {"mobilenetv3_large_075", "ghostnet_050"}
TEMPERATURE_BOUNDS = (0.05, 20.0)  # calibration.fit_temperature search range


def _locked(dataset: str):
    root = WORKSPACE_ROOT / "runs" / dataset
    selection = root / "selection" / "selection.json"
    paths = sorted((root / "test_evaluation").glob("*/seed_*/test_metrics.json"))
    if not selection.exists() or not paths:
        return None, []
    return json.loads(selection.read_text(encoding="utf-8")), [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def cmd_equivalence(args) -> None:
    from stats import _load_aligned_predictions

    rows = []
    for dataset in args.datasets:
        selection, records = _locked(dataset)
        if selection is None:
            print(f"{dataset}: not yet evaluated, skipped")
            continue
        ref = next(r for r in records if r["model_id"] == selection["selected_model_id"])
        for other in records:
            if other["model_id"] == ref["model_id"]:
                continue
            y, p_ref, p_other = _load_aligned_predictions(Path(ref["predictions"]), Path(other["predictions"]))
            diffs, point = _paired_macro_f1_differences(y, p_ref.argmax(1), p_other.argmax(1), args.n_bootstrap, args.seed)
            lo, hi = np.quantile(diffs, [args.alpha, 1 - args.alpha])
            row = {"dataset": dataset, "reference": ref["model_id"], "comparison": other["model_id"],
                   "macro_f1_difference": point, f"ci{int(100 * (1 - 2 * args.alpha))}_low": lo,
                   f"ci{int(100 * (1 - 2 * args.alpha))}_high": hi}
            for delta in args.margins:
                row[f"equivalent_delta_{delta:g}"] = bool(-delta < lo and hi < delta)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(args.output_dir / "equivalence_tost.csv", index=False)
    print(out.round(4).to_string(index=False))


def _paired_macro_f1_differences(y, pred_a, pred_b, n_bootstrap, seed):
    from sklearn.metrics import f1_score

    labels = np.arange(int(max(y.max(), pred_a.max(), pred_b.max())) + 1)
    rng = np.random.default_rng(seed)
    n = len(y)

    def diff(idx):
        return (f1_score(y[idx], pred_a[idx], labels=labels, average="macro", zero_division=0)
                - f1_score(y[idx], pred_b[idx], labels=labels, average="macro", zero_division=0))

    point = diff(np.arange(n))
    return np.array([diff(rng.integers(0, n, n)) for _ in range(n_bootstrap)]), float(point)


def cmd_seeds(args) -> None:
    import torch
    from torch.utils.data import DataLoader

    from config import FINAL
    from data import load_test, unpack_batch
    from metrics import classification_metrics
    from model_factory import build_from_spec
    from model_spec import ModelSpec

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for dataset in args.datasets:
        selection, records = _locked(dataset)
        if selection is None:
            print(f"{dataset}: not yet evaluated, skipped")
            continue
        manifest = WORKSPACE_ROOT / "data" / "manifests" / f"{dataset}.csv"
        final_dir = WORKSPACE_ROOT / "runs" / dataset / "final"
        for record in records:
            run_dir = final_dir / record["model_id"]
            runs = json.loads((run_dir / "all_seeds.json").read_text(encoding="utf-8"))
            spec = ModelSpec.from_dict(runs[0]["model_spec"])
            test_ds, class_to_idx = load_test(manifest, spec.resolution)
            loader = DataLoader(test_ds, batch_size=FINAL.batch_size, shuffle=False, num_workers=0)
            class_names = [n for n, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
            for run in runs:
                checkpoint = torch.load(run["checkpoint"], map_location="cpu", weights_only=False)
                model = build_from_spec(spec, len(class_names), pretrained=False)
                model.load_state_dict(checkpoint["state_dict"])
                model.to(device).eval()
                logits, labels = [], []
                with torch.inference_mode():
                    for batch in loader:
                        x, y, _ = unpack_batch(batch)
                        logits.append(model(x.to(device)).cpu().numpy())
                        labels.append(y.numpy())
                metrics = classification_metrics(np.concatenate(labels), np.concatenate(logits), class_names, FINAL.ece_bins)
                rows.append({"dataset": dataset, "model_id": record["model_id"], "seed": int(run["seed"]),
                             "is_locked_seed": int(run["seed"]) == int(record["seed"]),
                             "is_selected_model": record["model_id"] == selection["selected_model_id"],
                             "test_macro_f1": metrics["macro_f1"], "test_accuracy": metrics["accuracy"],
                             "val_macro_f1": run["val_metrics"]["macro_f1"]})
            print(f"{dataset}: {record['model_id']} done")
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(args.output_dir / "all_seed_test_metrics.csv", index=False)
    summary = per_seed.groupby(["dataset", "model_id"]).agg(
        n_seeds=("seed", "nunique"), test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_sd=("test_macro_f1", "std"), test_accuracy_mean=("test_accuracy", "mean"),
        test_accuracy_sd=("test_accuracy", "std"), test_macro_f1_min=("test_macro_f1", "min"),
        test_macro_f1_max=("test_macro_f1", "max"),
    ).reset_index()
    summary.to_csv(args.output_dir / "all_seed_test_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


def cmd_calibration(args) -> None:
    rows = []
    for dataset in args.datasets:
        _, records = _locked(dataset)
        for record in records:
            checkpoint = Path(record["checkpoint"])
            val = np.load(checkpoint.parent / f"{checkpoint.stem}_validation.npz")
            errors = int((val["logits"].argmax(1) != val["y_true"]).sum())
            temperature = float(record["temperature"])
            at_bound = any(np.isclose(temperature, bound, rtol=1e-3) for bound in TEMPERATURE_BOUNDS)
            rows.append({"dataset": dataset, "model_id": record["model_id"], "n_validation": len(val["y_true"]),
                         "validation_errors": errors, "temperature": temperature,
                         "temperature_at_bound": at_bound,
                         "calibration_identifiable": not at_bound and errors > 0})
    out = pd.DataFrame(rows)
    out.to_csv(args.output_dir / "calibration_identifiability.csv", index=False)
    print(out.round(4).to_string(index=False))


def cmd_pretraining(args) -> None:
    from scipy.stats import kendalltau, spearmanr

    rows = []
    for dataset in args.datasets:
        aggregate = WORKSPACE_ROOT / "runs" / dataset / "search" / "aggregate"
        pareto = pd.read_csv(aggregate / "nsga2_consolidated_pareto.csv")
        history = pd.read_csv(aggregate / "nsga2_all_runs_history.csv")
        history = history[~history["build_failed"].astype(bool)]
        random_init = history["backbone"].isin(RANDOM_INIT_BACKBONES)
        row = {"dataset": dataset, "pareto_size": len(pareto),
               "random_init_on_pareto": int(pareto["backbone"].isin(RANDOM_INIT_BACKBONES).sum()),
               "proxy_f1_median_random_init": float(history.loc[random_init, "proxy_macro_f1_median"].median()),
               "proxy_f1_median_pretrained": float(history.loc[~random_init, "proxy_macro_f1_median"].median())}
        # The run's own proxy-fidelity output (stats.py). An earlier version read a fixed
        # one-off file from the initial manifests, which gave stale correlations.
        fidelity = WORKSPACE_ROOT / "runs" / dataset / "statistics" / "proxy_fidelity.json"
        if not fidelity.exists():
            raise FileNotFoundError(f"{fidelity} missing; run stats.py for {dataset} first")
        if fidelity.exists():
            table = pd.DataFrame(json.loads(fidelity.read_text(encoding="utf-8"))["candidate_table"])
            table = table.dropna(subset=["proxy_macro_f1_median", "full_val_macro_f1"])
            for name, subset in (("all", table), ("pretrained_only", table[~table["backbone"].isin(RANDOM_INIT_BACKBONES)])):
                row[f"fidelity_n_{name}"] = len(subset)
                row[f"spearman_{name}"] = float(spearmanr(subset["proxy_macro_f1_median"], subset["full_val_macro_f1"]).statistic)
                row[f"kendall_{name}"] = float(kendalltau(subset["proxy_macro_f1_median"], subset["full_val_macro_f1"]).statistic)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(args.output_dir / "pretraining_sensitivity.csv", index=False)
    print(out.round(3).T.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    sub = parser.add_subparsers(dest="command", required=True)
    equivalence = sub.add_parser("equivalence")
    equivalence.add_argument("--margins", nargs="+", type=float, default=[0.01, 0.02, 0.03])
    equivalence.add_argument("--alpha", type=float, default=0.05)
    equivalence.add_argument("--n-bootstrap", type=int, default=5000)
    equivalence.add_argument("--seed", type=int, default=2026)
    sub.add_parser("seeds")
    sub.add_parser("calibration")
    sub.add_parser("pretraining")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    {"equivalence": cmd_equivalence, "seeds": cmd_seeds, "calibration": cmd_calibration,
     "pretraining": cmd_pretraining}[args.command](args)


if __name__ == "__main__":
    main()
