"""Publication tables, proxy fidelity, and paired model comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, kendalltau, spearmanr
from sklearn.metrics import f1_score

from metrics import mcnemar_test
from select_model import load_all_seeds_runs


def holm_adjust(p_values: List[float]) -> List[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def _evaluation_records(evaluation_dir: Path) -> pd.DataFrame:
    rows = []
    for path in evaluation_dir.rglob("test_metrics.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        raw, cal = record["raw_metrics"], record["calibrated_metrics"]
        row = {
            "model_id": record["model_id"], "role": record["role"], "seed": record["seed"],
            "predictions": record["predictions"], "temperature": record["temperature"],
        }
        for prefix, metrics in (("raw", raw), ("calibrated", cal)):
            for name in ("accuracy", "balanced_accuracy", "macro_f1", "nll", "brier", "ece"):
                row[f"{prefix}_{name}"] = metrics[name]
        for name, ci in record["raw_confidence_intervals"].items():
            row[f"raw_{name}_ci_low"] = ci["lower"]
            row[f"raw_{name}_ci_high"] = ci["upper"]
        # Exact interval for accuracy: the bootstrap interval collapses to a
        # point when every test image is classified correctly.
        n = int(raw["n_samples"])
        exact = binomtest(int(round(raw["accuracy"] * n)), n).proportion_ci(0.95, method="exact")
        row["raw_accuracy_cp_low"], row["raw_accuracy_cp_high"] = float(exact.low), float(exact.high)
        rows.append(row)
    return pd.DataFrame(rows)


def _load_aligned_predictions(path_a: Path, path_b: Path):
    a, b = np.load(path_a, allow_pickle=False), np.load(path_b, allow_pickle=False)
    order_a = np.argsort(a["sample_ids"])
    order_b = np.argsort(b["sample_ids"])
    ids_a, ids_b = a["sample_ids"][order_a], b["sample_ids"][order_b]
    if not np.array_equal(ids_a, ids_b):
        raise ValueError(f"Test membership differs: {path_a} vs {path_b}")
    y_a, y_b = a["y_true"][order_a], b["y_true"][order_b]
    if not np.array_equal(y_a, y_b):
        raise ValueError("Aligned sample IDs have different labels")
    return y_a, a["probabilities"][order_a], b["probabilities"][order_b]


def paired_bootstrap_macro_f1(y_true, probs_a, probs_b, n_bootstrap=5000, seed=2026) -> dict:
    """Paired bootstrap on the macro-F1 difference (model A minus model B).

    Primary ``ci_low``/``ci_high`` use the standard i.i.d. bootstrap; a
    class-stratified interval is reported alongside (typically narrower). Both
    resamples reuse the same paired indices for A and B so the comparison stays
    paired on identical test items.
    """
    rng = np.random.default_rng(seed)
    pred_a, pred_b = probs_a.argmax(axis=1), probs_b.argmax(axis=1)
    labels = np.arange(probs_a.shape[1])
    n = len(y_true)
    class_indices = [np.flatnonzero(y_true == label) for label in np.unique(y_true)]

    def macro(indices):
        return (f1_score(y_true[indices], pred_a[indices], labels=labels, average="macro", zero_division=0)
                - f1_score(y_true[indices], pred_b[indices], labels=labels, average="macro", zero_division=0))

    iid_diffs, stratified_diffs = [], []
    for _ in range(n_bootstrap):
        iid_diffs.append(macro(rng.integers(0, n, n)))
        stratified_diffs.append(macro(np.concatenate([
            rng.choice(indices, size=len(indices), replace=True) for indices in class_indices
        ])))
    iid_diffs = np.asarray(iid_diffs)
    stratified_diffs = np.asarray(stratified_diffs)
    point = float(f1_score(y_true, pred_a, labels=labels, average="macro", zero_division=0)
                  - f1_score(y_true, pred_b, labels=labels, average="macro", zero_division=0))
    return {
        "difference": point,
        "ci_low": float(np.quantile(iid_diffs, 0.025)),
        "ci_high": float(np.quantile(iid_diffs, 0.975)),
        "probability_a_better": float(np.mean(iid_diffs > 0)),
        "ci_low_stratified": float(np.quantile(stratified_diffs, 0.025)),
        "ci_high_stratified": float(np.quantile(stratified_diffs, 0.975)),
        "probability_a_better_stratified": float(np.mean(stratified_diffs > 0)),
        "bootstrap_method": "iid_primary_with_class_stratified",
    }


def pairwise_comparisons(evaluations: pd.DataFrame, output: Path, reference_model: str | None = None) -> pd.DataFrame:
    if evaluations.empty:
        return pd.DataFrame()
    if reference_model is None:
        searched = evaluations[evaluations["role"] == "searched"]
        if searched.empty:
            raise ValueError("No searched model evaluation found; specify --reference-model")
        unique_searched = sorted(searched["model_id"].unique())
        if len(unique_searched) > 1:
            raise ValueError(
                "Multiple searched models were evaluated on the test set "
                f"({unique_searched}); pass --reference-model to name the proposed model "
                "so the paired comparison reference is unambiguous."
            )
        reference_model = unique_searched[0]
    reference = evaluations[evaluations["model_id"] == reference_model]
    if len(reference) != 1:
        raise ValueError(f"Expected one evaluation for reference {reference_model}, found {len(reference)}")
    ref = reference.iloc[0]
    rows = []
    for _, other in evaluations[evaluations["model_id"] != reference_model].iterrows():
        y_true, p_ref, p_other = _load_aligned_predictions(Path(ref["predictions"]), Path(other["predictions"]))
        mc = mcnemar_test(y_true, p_ref.argmax(axis=1), p_other.argmax(axis=1))
        effect = paired_bootstrap_macro_f1(y_true, p_ref, p_other)
        rows.append({
            "reference": reference_model, "comparison": other["model_id"],
            **mc, **{f"macro_f1_{k}": v for k, v in effect.items()},
        })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["p_holm"] = holm_adjust(frame["p_value"].tolist())
        frame["significant_0_05"] = frame["p_holm"] < 0.05
    frame.to_csv(output, index=False)
    return frame


LOW_SUPPORT = 10  # test images per class below which per-class estimates are flagged


def per_class_metrics(evaluations: pd.DataFrame, n_bootstrap=5000, seed=2026) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-class support, precision, recall and F1 with intervals, for every evaluation.

    F1 gets a percentile bootstrap interval (resampling test images i.i.d.).
    Recall also gets an exact Clopper-Pearson interval, which stays valid for
    classes with only a handful of test images, where the bootstrap does not.
    The sensitivity table recomputes macro-F1 without the classes whose test
    support is below LOW_SUPPORT, so a reader can see how much they move it.
    """
    from sklearn.metrics import precision_recall_fscore_support
    rows, sensitivity = [], []
    for _, ev in evaluations.iterrows():
        z = np.load(ev["predictions"], allow_pickle=False)
        y_true, pred = z["y_true"], z["probabilities"].argmax(axis=1)
        names = [str(n) for n in z["class_names"]]
        labels = np.arange(len(names))
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, pred, labels=labels, zero_division=0)
        rng = np.random.default_rng(seed)
        boot = np.empty((n_bootstrap, len(labels)))
        for b in range(n_bootstrap):
            idx = rng.integers(0, len(y_true), len(y_true))
            boot[b] = precision_recall_fscore_support(
                y_true[idx], pred[idx], labels=labels, zero_division=0)[2]
        for k, name in enumerate(names):
            hits = int(((y_true == k) & (pred == k)).sum())
            cp = binomtest(hits, int(support[k])).proportion_ci(0.95, method="exact") if support[k] else None
            rows.append({
                "model_id": ev["model_id"], "role": ev["role"], "seed": ev["seed"], "class": name,
                "support": int(support[k]), "low_support": bool(support[k] < LOW_SUPPORT),
                "precision": float(precision[k]), "recall": float(recall[k]), "f1": float(f1[k]),
                "f1_ci_low": float(np.quantile(boot[:, k], 0.025)),
                "f1_ci_high": float(np.quantile(boot[:, k], 0.975)),
                "recall_cp_low": float(cp.low) if cp else np.nan,
                "recall_cp_high": float(cp.high) if cp else np.nan,
            })
        kept = labels[support >= LOW_SUPPORT]
        sensitivity.append({
            "model_id": ev["model_id"], "role": ev["role"], "seed": ev["seed"],
            "macro_f1_all_classes": float(f1.mean()),
            "macro_f1_without_low_support": float(f1[kept].mean()) if len(kept) else np.nan,
            "low_support_classes": ";".join(names[k] for k in labels if support[k] < LOW_SUPPORT),
        })
    return pd.DataFrame(rows), pd.DataFrame(sensitivity)


def validation_seed_summary(final_dir: Path) -> pd.DataFrame:
    frame = load_all_seeds_runs(final_dir)
    if frame.empty:
        return frame
    summary = frame.groupby(["model_id", "role"]).agg(
        n_seeds=("seed", "nunique"),
        val_macro_f1_mean=("val_macro_f1", "mean"),
        val_macro_f1_std=("val_macro_f1", "std"),
        val_macro_f1_median=("val_macro_f1", "median"),
        val_balanced_accuracy_mean=("val_balanced_accuracy", "mean"),
        val_ece_mean=("val_ece", "mean"),
    ).reset_index()
    return summary


def proxy_fidelity(search_history: Path, proxy_candidates: Path, final_dir: Path) -> dict:
    # Proxy scores come from the candidates file itself: they are the exact
    # values proxy_validation.py stratified on (failed builds dropped, earliest
    # evaluation kept). Re-reading `search_history` here would pick a different
    # seed's evaluation of the same configuration, or a failed build's NaN.
    # `search_history` is kept in the signature for CLI compatibility.
    selected = pd.read_csv(proxy_candidates)
    ids = selected["genotype_id"].tolist()
    # Exclude baseline runs, but keep both searched and proxy_validation roles.
    runs = load_all_seeds_runs(final_dir)
    if not runs.empty:
        runs = runs[runs["role"].isin(["searched", "proxy_validation"])].copy()
    runs = runs[runs["configuration_id"].isin(ids)]
    if runs.empty:
        final_frame = pd.DataFrame(columns=["genotype_id", "full_val_macro_f1"])
    else:
        final_frame = (
            runs.groupby("configuration_id", as_index=False)["val_macro_f1"].median()
            .rename(columns={"configuration_id": "genotype_id", "val_macro_f1": "full_val_macro_f1"})
        )
    merged = selected.merge(final_frame, on="genotype_id", how="left")
    clean_merged = merged.dropna(subset=["proxy_macro_f1_median", "full_val_macro_f1"])
    if len(clean_merged) < 8:
        raise ValueError(f"Proxy fidelity requires at least 8 fully trained stratified candidates; found {len(clean_merged)}")
    spearman = spearmanr(clean_merged["proxy_macro_f1_median"], clean_merged["full_val_macro_f1"], nan_policy="omit")
    kendall = kendalltau(clean_merged["proxy_macro_f1_median"], clean_merged["full_val_macro_f1"], nan_policy="omit")
    return {
        "n_candidates": int(len(clean_merged)),
        "spearman_rho": float(spearman.statistic), "spearman_p": float(spearman.pvalue),
        "kendall_tau": float(kendall.statistic), "kendall_p": float(kendall.pvalue),
        "candidate_table": merged.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-dir", type=Path, default=Path("runs/test_evaluation"))
    parser.add_argument("--final-dir", type=Path, default=Path("runs/final"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/statistics"))
    parser.add_argument("--reference-model")
    parser.add_argument("--search-history", type=Path)
    parser.add_argument("--proxy-candidates", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    evaluations = _evaluation_records(args.evaluation_dir)
    evaluations.to_csv(args.output_dir / "test_summary.csv", index=False)
    validation_seed_summary(args.final_dir).to_csv(args.output_dir / "validation_seed_summary.csv", index=False)
    if not evaluations.empty:
        per_class, sensitivity = per_class_metrics(evaluations)
        per_class.to_csv(args.output_dir / "per_class_metrics.csv", index=False)
        sensitivity.to_csv(args.output_dir / "macro_f1_low_support_sensitivity.csv", index=False)
    if len(evaluations) >= 2:
        pairwise_comparisons(evaluations, args.output_dir / "paired_comparisons.csv", args.reference_model)
    if args.search_history and args.proxy_candidates:
        result = proxy_fidelity(args.search_history, args.proxy_candidates, args.final_dir)
        (args.output_dir / "proxy_fidelity.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
