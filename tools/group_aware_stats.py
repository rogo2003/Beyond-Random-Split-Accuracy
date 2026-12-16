"""Group-aware (cluster) bootstrap re-analysis of the locked test results.

Reviewer request: the test-set inference treated images as independent, although
several test images can belong to one duplicate group (manifest ``group_id``).
This script re-analyses the *saved* locked test predictions (no retraining, no new
inference) and resamples whole duplicate groups instead of images:

* per-model 95% percentile intervals for test macro-F1 and accuracy. Primary:
  class-stratified group bootstrap (groups resampled within each class, so the
  number of test groups per class is fixed as in the split design). Reported for
  sensitivity: unstratified group bootstrap, and the image-level bootstrap
  (stratified and unstratified) recomputed by the same code. Unstratified
  resampling can drop a class with only two or three test groups from a
  replicate, which then scores F1 = 0 for that class and dominates the lower
  bound on SL;
* paired selected-minus-baseline macro-F1 differences: 95% interval, 90% TOST
  interval, and a Bonferroni-adjusted TOST interval for the family of seven
  comparisons per dataset (1 - 2 * 0.05 / 7 = 98.57% interval), with equivalence
  decisions at delta in {0.01, 0.02, 0.03} and the minimum detectable difference;
* clustered McNemar test (Durkalski et al. 2003) next to the exact McNemar test,
  both Holm-corrected over the seven comparisons;
* group-aware 95% interval for the robustness difference in mean corrupted
  macro-F1 (from the saved corrupted predictions);
* per-class test F1 with a 95% interval (class-stratified group bootstrap);
* five-seed test summary (median, SD, range) next to the locked checkpoint.

Resampling: B = 5000, seed 2026. A bootstrap replicate draws G groups with
replacement from the G test groups; every image is weighted by the number of
times its group was drawn. The image-level bootstrap is the same with every image
its own group. Macro-F1 averages over all classes of the dataset, with F1 = 0 for
a class that has no true and no predicted image in a replicate (as in the
original analysis, sklearn ``zero_division=0`` with fixed labels).

Reads runs/, data/manifests/, audits/tau8/robustness and audits/tau8/secondary;
writes audits/tau8/group_aware/ only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stats import holm_adjust  # noqa: E402
from metrics import mcnemar_test  # noqa: E402

DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
OUT = ROOT / "audits" / "tau8" / "group_aware"
ROBUSTNESS = ROOT / "audits" / "tau8" / "robustness"
SEEDS_CSV = ROOT / "audits" / "tau8" / "secondary" / "all_seed_test_metrics.csv"
ALPHA = 0.05
MARGINS = (0.01, 0.02, 0.03)


# ------------------------------------------------------------------ helpers
def test_groups(dataset: str, sample_ids: np.ndarray, manifest_dir: Path) -> np.ndarray:
    """Integer group index for each test image, aligned with ``sample_ids``."""
    m = pd.read_csv(manifest_dir / f"{dataset}.csv", usecols=["sample_id", "group_id", "split", "include"])
    m = m[(m["split"] == "test") & (m["include"] == True)].set_index("sample_id")  # noqa: E712
    if set(m.index) != set(sample_ids):
        raise ValueError(f"{dataset}: prediction sample ids differ from the manifest test split")
    codes, _ = pd.factorize(m.loc[sample_ids, "group_id"].to_numpy())
    return codes


def weight_matrix(groups: np.ndarray, n_boot: int, seed: int, strata: np.ndarray | None = None) -> np.ndarray:
    """(n_boot, n_images) bootstrap weights: images inherit the draw count of their group.

    With ``strata`` (the class label of each image), groups are resampled separately within each
    class, keeping the number of test groups per class fixed, as in the split design (groups were
    allocated to test separately for each class; a group never spans classes)."""
    rng = np.random.default_rng(seed)
    g = int(groups.max()) + 1
    if strata is None:
        pools = [np.arange(g)]
    else:
        group_class = np.full(g, -1)
        group_class[groups] = strata
        for gi in range(g):  # a group must carry one class only
            if len(np.unique(strata[groups == gi])) != 1:
                raise ValueError("a duplicate group spans several classes")
        pools = [np.flatnonzero(group_class == c) for c in np.unique(strata)]
    counts = np.zeros((n_boot, g))
    for pool in pools:
        draws = pool[rng.integers(0, len(pool), size=(n_boot, len(pool)))]
        for b in range(n_boot):
            counts[b] += np.bincount(draws[b], minlength=g)
    return counts[:, groups]


def macro_f1_weighted(y: np.ndarray, pred: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """Macro-F1 for each row of weights ``w`` (n_boot, n) -> (n_boot,)."""
    return class_f1_weighted(y, pred, w, k).mean(1)


def class_f1_weighted(y: np.ndarray, pred: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """Per-class F1 for each row of weights ``w`` (n_boot, n) -> (n_boot, k)."""
    tp = np.zeros((w.shape[0], k))
    fp = np.zeros((w.shape[0], k))
    fn = np.zeros((w.shape[0], k))
    hit = y == pred
    for c in range(k):
        tp[:, c] = w[:, hit & (y == c)].sum(1)
        fp[:, c] = w[:, ~hit & (pred == c)].sum(1)
        fn[:, c] = w[:, ~hit & (y == c)].sum(1)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)


def accuracy_weighted(y, pred, w):
    return (w * (y == pred)).sum(1) / w.sum(1)


def clustered_mcnemar(y, pred_a, pred_b, groups) -> float:
    """Durkalski et al. (2003) clustered McNemar test, chi-square with 1 df."""
    a_ok, b_ok = pred_a == y, pred_b == y
    g = int(groups.max()) + 1
    b = np.bincount(groups, weights=(a_ok & ~b_ok).astype(float), minlength=g)
    c = np.bincount(groups, weights=(~a_ok & b_ok).astype(float), minlength=g)
    den = float(((b - c) ** 2).sum())
    if den == 0:
        return 1.0
    return float(chi2.sf((b.sum() - c.sum()) ** 2 / den, 1))


def locked(dataset: str, runs_root: Path):
    root = runs_root / dataset
    selection = json.loads((root / "selection" / "selection.json").read_text(encoding="utf-8"))
    records = []
    for p in sorted((root / "test_evaluation").glob("*/seed_*/test_metrics.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        r["predictions"] = str(p.parent / "test_predictions.npz")  # recorded paths may be from another machine
        records.append(r)
    return selection, records


def load_predictions(record):
    z = np.load(record["predictions"], allow_pickle=False)
    order = np.argsort(z["sample_ids"])
    return z["sample_ids"][order], z["y_true"][order].astype(int), z["probabilities"][order].argmax(1)


def q(arr, p):
    return float(np.quantile(arr, p))


# ------------------------------------------------------------------ analyses
def analyse_dataset(dataset: str, n_boot: int, seed: int, runs_root: Path, manifest_dir: Path):
    selection, records = locked(dataset, runs_root)
    sel_id = selection["selected_model_id"]
    preds = {}
    ids = y = None
    for r in records:
        s_ids, s_y, p = load_predictions(r)
        if ids is None:
            ids, y = s_ids, s_y
        elif not (np.array_equal(ids, s_ids) and np.array_equal(y, s_y)):
            raise ValueError(f"{dataset}: test membership differs for {r['model_id']}")
        preds[r["model_id"]] = (p, r)
    k = int(max(y.max(), max(p.max() for p, _ in preds.values()))) + 1
    groups = test_groups(dataset, ids, manifest_dir)
    sizes = np.bincount(groups)
    print(f"{dataset}: {len(y)} test images, {len(sizes)} groups, {int((sizes > 1).sum())} with >1 image "
          f"({int(sizes[sizes > 1].sum())} images), largest {int(sizes.max())}", flush=True)

    images = np.arange(len(y))
    weights = {"group_strat": weight_matrix(groups, n_boot, seed, y), "group": weight_matrix(groups, n_boot, seed),
               "iid_strat": weight_matrix(images, n_boot, seed, y), "iid": weight_matrix(images, n_boot, seed)}
    ones = np.ones((1, len(y)))

    f1 = {}
    model_rows, class_rows = [], []
    for mid, (p, r) in preds.items():
        point = float(macro_f1_weighted(y, p, ones, k)[0])
        f1[mid] = {kind: macro_f1_weighted(y, p, wm, k) for kind, wm in weights.items()}
        acc_g = accuracy_weighted(y, p, weights["group_strat"])
        ci = r["raw_confidence_intervals"]["macro_f1"]
        row = {"dataset": dataset, "model_id": mid, "is_selected": mid == sel_id, "seed": r["seed"],
               "n_test": len(y), "n_groups": len(sizes), "macro_f1": point,
               "macro_f1_ci95_low_original": ci["lower"], "macro_f1_ci95_high_original": ci["upper"]}
        for kind in weights:
            row[f"macro_f1_ci95_low_{kind}"] = q(f1[mid][kind], 0.025)
            row[f"macro_f1_ci95_high_{kind}"] = q(f1[mid][kind], 0.975)
        row.update({"accuracy": float(np.mean(p == y)),
                    "accuracy_ci95_low_group_strat": q(acc_g, 0.025), "accuracy_ci95_high_group_strat": q(acc_g, 0.975)})
        width = lambda kind: row[f"macro_f1_ci95_high_{kind}"] - row[f"macro_f1_ci95_low_{kind}"]  # noqa: E731
        row["width_ratio_group_strat_vs_iid_strat"] = width("group_strat") / max(width("iid_strat"), 1e-12)
        row["width_ratio_group_vs_iid"] = width("group") / max(width("iid"), 1e-12)
        model_rows.append(row)
        cf_point = class_f1_weighted(y, p, ones, k)[0]
        cf_boot = class_f1_weighted(y, p, weights["group_strat"], k)
        for c in range(k):
            class_rows.append({"dataset": dataset, "model_id": mid, "is_selected": mid == sel_id, "label_idx": c,
                               "support": int((y == c).sum()), "n_groups": int(len(np.unique(groups[y == c]))),
                               "f1": float(cf_point[c]), "f1_ci95_low_group_strat": q(cf_boot[:, c], 0.025),
                               "f1_ci95_high_group_strat": q(cf_boot[:, c], 0.975)})

    m = len(preds) - 1  # comparisons in the family
    a_bonf = ALPHA / m
    pair_rows = []
    sel_p = preds[sel_id][0]
    for mid, (p, _) in preds.items():
        if mid == sel_id:
            continue
        point = float(macro_f1_weighted(y, sel_p, ones, k)[0] - macro_f1_weighted(y, p, ones, k)[0])
        row = {"dataset": dataset, "reference": sel_id, "comparison": mid, "n_comparisons": m,
               "macro_f1_difference": point}
        for kind in weights:
            d = f1[sel_id][kind] - f1[mid][kind]
            lo95, hi95 = q(d, 0.025), q(d, 0.975)
            se = (hi95 - lo95) / (2 * norm.ppf(0.975))
            row.update({
                f"ci95_low_{kind}": lo95, f"ci95_high_{kind}": hi95,
                f"ci90_low_{kind}": q(d, ALPHA), f"ci90_high_{kind}": q(d, 1 - ALPHA),
                f"ci_bonf_low_{kind}": q(d, a_bonf), f"ci_bonf_high_{kind}": q(d, 1 - a_bonf),
                f"mdd_{kind}": (norm.ppf(1 - ALPHA / 2) + norm.ppf(0.8)) * se,
                f"mdd_holm_{kind}": (norm.ppf(1 - a_bonf / 2) + norm.ppf(0.8)) * se,
            })
            for delta in MARGINS:
                row[f"equiv90_{kind}_d{delta:g}"] = bool(-delta < row[f"ci90_low_{kind}"] and row[f"ci90_high_{kind}"] < delta)
                row[f"equivbonf_{kind}_d{delta:g}"] = bool(-delta < row[f"ci_bonf_low_{kind}"] and row[f"ci_bonf_high_{kind}"] < delta)
        mc = mcnemar_test(y, sel_p, p)
        row.update({"b_selected_only_correct": mc["a_correct_b_wrong"], "c_baseline_only_correct": mc["a_wrong_b_correct"],
                    "p_exact_mcnemar": mc["p_value"], "p_clustered_mcnemar": clustered_mcnemar(y, sel_p, p, groups)})
        pair_rows.append(row)
    pairs = pd.DataFrame(pair_rows)
    pairs["p_exact_mcnemar_holm"] = holm_adjust(pairs["p_exact_mcnemar"].tolist())
    pairs["p_clustered_mcnemar_holm"] = holm_adjust(pairs["p_clustered_mcnemar"].tolist())
    pairs["bonferroni_ci_level"] = 1 - 2 * a_bonf

    return pd.DataFrame(model_rows), pairs, groups, ids, sel_id, k, pd.DataFrame(class_rows)


def robustness_dataset(dataset, groups, ids, sel_id, k, n_boot, seed):
    path = ROBUSTNESS / f"predictions_{dataset}.npz"
    if not path.exists():
        return pd.DataFrame()
    z = np.load(path, allow_pickle=True)  # sample_ids saved as an object array by robustness_eval.py
    order = np.argsort(z["sample_ids"])
    if not np.array_equal(z["sample_ids"][order], ids):
        raise ValueError(f"{dataset}: robustness sample ids differ from the locked test predictions")
    y = z["y_true"][order].astype(int)
    keys = [key for key in z.keys() if key.count("|") == 2]
    models = sorted({key.split("|")[0] for key in keys})
    images = np.arange(len(y))
    w = {"group_strat": weight_matrix(groups, n_boot, seed, y), "group": weight_matrix(groups, n_boot, seed),
         "iid_strat": weight_matrix(images, n_boot, seed, y), "iid": weight_matrix(images, n_boot, seed)}
    ones = np.ones((1, len(y)))

    def mean_corrupted(mid, weights):
        conds = [key for key in keys if key.startswith(mid + "|") and key.split("|")[1] != "clean"]
        return np.mean([macro_f1_weighted(y, z[key][order], weights, k) for key in conds], axis=0)

    sel = {kind: mean_corrupted(sel_id, wm) for kind, wm in w.items()}
    sel_point = float(mean_corrupted(sel_id, ones)[0])
    rows = []
    for mid in models:
        if mid == sel_id:
            continue
        row = {"dataset": dataset, "reference": sel_id, "comparison": mid,
               "mean_corrupted_macro_f1_difference": sel_point - float(mean_corrupted(mid, ones)[0])}
        for kind, wm in w.items():
            d = sel[kind] - mean_corrupted(mid, wm)
            row[f"ci95_low_{kind}"], row[f"ci95_high_{kind}"] = q(d, 0.025), q(d, 0.975)
        rows.append(row)
    return pd.DataFrame(rows)


def seed_table(models: pd.DataFrame) -> pd.DataFrame:
    seeds = pd.read_csv(SEEDS_CSV)
    summary = seeds.groupby(["dataset", "model_id"])["test_macro_f1"].agg(
        n_seeds="count", seed_median="median", seed_sd="std", seed_min="min", seed_max="max").reset_index()
    out = models.merge(summary, on=["dataset", "model_id"], how="left")
    locked_from_seeds = seeds[seeds["is_locked_seed"]].set_index(["dataset", "model_id"])["test_macro_f1"]
    out["locked_check_abs_diff"] = [abs(r.macro_f1 - locked_from_seeds.get((r.dataset, r.model_id), np.nan))
                                    for r in out.itertuples()]
    return out[["dataset", "model_id", "is_selected", "seed", "macro_f1", "macro_f1_ci95_low_group_strat",
                "macro_f1_ci95_high_group_strat", "n_seeds", "seed_median", "seed_sd", "seed_min", "seed_max",
                "locked_check_abs_diff"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--output-dir", type=Path, default=OUT)
    ap.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    ap.add_argument("--manifest-dir", type=Path, default=ROOT / "data" / "manifests")
    ap.add_argument("--no-robustness", action="store_true", help="skip the robustness and seed analyses (initial manifests)")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_models, all_pairs, all_rob, all_class = [], [], [], []
    for ds in args.datasets:
        models, pairs, groups, ids, sel_id, k, per_class = analyse_dataset(ds, args.n_bootstrap, args.seed, args.runs_root, args.manifest_dir)
        all_models.append(models)
        all_class.append(per_class)
        all_pairs.append(pairs)
        if not args.no_robustness:
            all_rob.append(robustness_dataset(ds, groups, ids, sel_id, k, args.n_bootstrap, args.seed))
    models = pd.concat(all_models, ignore_index=True)
    pairs = pd.concat(all_pairs, ignore_index=True)
    models.to_csv(args.output_dir / "model_cis.csv", index=False)
    pd.concat(all_class, ignore_index=True).to_csv(args.output_dir / "per_class_cis.csv", index=False)
    pairs.to_csv(args.output_dir / "paired_comparisons.csv", index=False)
    if not args.no_robustness:
        pd.concat(all_rob, ignore_index=True).to_csv(args.output_dir / "robustness_paired.csv", index=False)
        seed_table(models).to_csv(args.output_dir / "seed_table.csv", index=False)

    summary = []
    for ds, g in pairs.groupby("dataset", sort=False):
        row = {"dataset": ds,
               "n_sig_exact_holm": int((g["p_exact_mcnemar_holm"] < ALPHA).sum()),
               "n_sig_clustered_holm": int((g["p_clustered_mcnemar_holm"] < ALPHA).sum()),
               }
        for kind in ("iid", "iid_strat", "group", "group_strat"):
            row[f"n_ci95_excl0_{kind}"] = int(((g[f"ci95_low_{kind}"] > 0) | (g[f"ci95_high_{kind}"] < 0)).sum())
            row[f"median_mdd_{kind}"] = float(g[f"mdd_{kind}"].median())
            row[f"median_mdd_holm_{kind}"] = float(g[f"mdd_holm_{kind}"].median())
            for delta in MARGINS:
                row[f"n_equiv90_{kind}_d{delta:g}"] = int(g[f"equiv90_{kind}_d{delta:g}"].sum())
                row[f"n_equivbonf_{kind}_d{delta:g}"] = int(g[f"equivbonf_{kind}_d{delta:g}"].sum())
        summary.append(row)
    pd.DataFrame(summary).to_csv(args.output_dir / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(models[["dataset", "model_id", "macro_f1", "macro_f1_ci95_low_original", "macro_f1_ci95_high_original",
                  "macro_f1_ci95_low_iid_strat", "macro_f1_ci95_high_iid_strat", "macro_f1_ci95_low_group_strat",
                  "macro_f1_ci95_high_group_strat", "width_ratio_group_strat_vs_iid_strat", "width_ratio_group_vs_iid"]].round(4).to_string(index=False))
    print(pd.DataFrame(summary).T.to_string())


if __name__ == "__main__":
    main()
