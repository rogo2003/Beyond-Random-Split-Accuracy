"""Sensitivity analysis for the near-duplicate Hamming threshold tau_near.

Complements tools/near_duplicate_radius_sweep.py (data-level counts per tau)
with the two remaining pieces of the duplicate-threshold audit:

``bands``      Sample image pairs from Hamming-distance bands (within each
               dataset, any split) and write a review sheet. A person marks
               each pair duplicate / near_duplicate / distinct.
``precision``  Summarize a filled review sheet: per-band precision (share of
               pairs judged duplicate or near_duplicate) with exact
               Clopper-Pearson 95% intervals.
``outcome``    For each tau, remove every test image whose duplicate group
               (existing group_id, extended by dHash pairs within tau) spans
               more than one split, then recompute test macro-F1/accuracy of
               every evaluated model and the exact McNemar + Holm comparison
               of the selected model against each baseline. Optionally also
               removes human-verified duplicates from an extra exclusion list
               (e.g. from tools/embedding_duplicate_audit.py).

Read-only with respect to pipeline state: reads manifests and saved test
predictions, writes only under ``audits/tau_sensitivity/``. Removing test
images does not undo the effect of leaked *training* images on other test
images; that requires re-splitting at the adopted tau and retraining.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import BKTree, load_manifest
from metrics import mcnemar_test
from near_duplicate_radius_sweep import _UnionFind
from stats import holm_adjust

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
DEFAULT_TAUS = [0, 2, 4, 6, 8, 10, 12, 16, 20]
DEFAULT_BANDS = [(0, 0), (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 16), (17, 20), (21, 24)]
OUTPUT_DIR = WORKSPACE_ROOT / "audits" / "tau_sensitivity"
POSITIVE_VERDICTS = {"duplicate", "near_duplicate"}
# Overridable (--manifests-dir / --runs-root) so the audit can be run on archived runs,
# e.g. the initial tau=0 manifests and runs after the final re-split.
MANIFESTS_DIR = WORKSPACE_ROOT / "data" / "manifests"
RUNS_ROOT = WORKSPACE_ROOT / "runs"


def _raw_manifest(dataset: str) -> pd.DataFrame:
    df = load_manifest(MANIFESTS_DIR / f"{dataset}.csv", verify_paths=False)
    df = df[df["include"] & ~df["is_augmented"]].reset_index(drop=True)
    df["dhash64"] = df["dhash64"].apply(int)
    return df


def _hash_words(hashes: list[int]) -> np.ndarray:
    """Split 256-bit hashes into four uint64 words for vectorized popcounts."""
    mask = (1 << 64) - 1
    return np.array([[(h >> (64 * k)) & mask for k in range(4)] for h in hashes], dtype=np.uint64)


def _pairs_within(df: pd.DataFrame, max_distance: int) -> pd.DataFrame:
    words = _hash_words(df["dhash64"].tolist())
    rows = []
    for i in range(len(df) - 1):
        distance = np.bitwise_count(words[i + 1:] ^ words[i]).sum(axis=1)
        for offset in np.flatnonzero(distance <= max_distance):
            rows.append((i, i + 1 + int(offset), int(distance[offset])))
    return pd.DataFrame(rows, columns=["i", "j", "hamming"])


def cmd_bands(args) -> None:
    rng = np.random.default_rng(args.seed)
    bands = DEFAULT_BANDS
    max_distance = max(hi for _, hi in bands)
    review = []
    for dataset in args.datasets:
        df = _raw_manifest(dataset)
        pairs = _pairs_within(df, max_distance)
        print(f"{dataset}: {len(pairs)} pairs within {max_distance} bits")
        for lo, hi in bands:
            band = pairs[(pairs["hamming"] >= lo) & (pairs["hamming"] <= hi)]
            take = band.iloc[rng.choice(len(band), size=min(args.per_band, len(band)), replace=False)] if len(band) else band
            for _, pair in take.iterrows():
                a, b = df.iloc[int(pair["i"])], df.iloc[int(pair["j"])]
                review.append({
                    "review_id": len(review) + 1, "dataset": dataset, "band": f"{lo}-{hi}",
                    "hamming": int(pair["hamming"]), "n_pairs_in_band": len(band),
                    "same_label": a["label"] == b["label"], "same_split": a["split"] == b["split"],
                    "a_sample_id": a["sample_id"], "a_label": a["label"], "a_split": a["split"], "a_path": a["path"],
                    "b_sample_id": b["sample_id"], "b_label": b["label"], "b_split": b["split"], "b_path": b["path"],
                    "verdict": "",
                })
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(review)
    frame.to_csv(out / "band_review_pairs.csv", index=False)

    def img(path: str) -> str:
        return f'<img src="{html.escape(Path(path).as_uri())}" loading="lazy">'
    body = "\n".join(
        f"<tr><td>{r.review_id}</td><td>{html.escape(r.dataset)}<br>band {r.band}<br>{r.hamming} bits</td>"
        f"<td>{img(r.a_path)}<br>{html.escape(r.a_label)} / {r.a_split}</td>"
        f"<td>{img(r.b_path)}<br>{html.escape(r.b_label)} / {r.b_split}</td></tr>"
        for r in frame.itertuples()
    )
    (out / "band_review_sheet.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Hamming band review</title>"
        "<style>body{font-family:sans-serif}td{vertical-align:top;padding:6px;border-bottom:1px solid #ccc}"
        "img{width:240px;height:240px;object-fit:contain;background:#eee}</style>"
        "<p>Judge each pair blind to the band if possible. Record duplicate / near_duplicate / distinct "
        "in band_review_pairs.csv by review_id.</p>"
        f"<table><tr><th>id</th><th>pair</th><th>image A</th><th>image B</th></tr>{body}</table>",
        encoding="utf-8",
    )
    print(f"Wrote {len(frame)} pairs to {out / 'band_review_pairs.csv'}")


def cmd_precision(args) -> None:
    from scipy.stats import binomtest

    frame = pd.read_csv(args.review_csv)
    judged = frame[frame["verdict"].astype(str).str.strip().str.len() > 0].copy()
    judged["positive"] = judged["verdict"].str.strip().str.lower().isin(POSITIVE_VERDICTS)
    rows = []
    for (dataset, band), group in judged.groupby(["dataset", "band"], sort=False):
        k, n = int(group["positive"].sum()), len(group)
        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
        rows.append({"dataset": dataset, "band": band, "n_judged": n, "n_duplicate": k,
                     "precision": k / n, "ci_low": ci.low, "ci_high": ci.high})
    out = pd.DataFrame(rows)
    out.to_csv(args.output_dir / "band_precision.csv", index=False)
    print(out.round(3).to_string(index=False))


def leaking_test_ids(df: pd.DataFrame, tau: int) -> tuple[set[str], int]:
    """Test sample_ids in groups spanning >1 split at radius tau, and cross-label merges."""
    uf = _UnionFind(len(df))
    first: dict[str, int] = {}
    for idx, gid in enumerate(df["group_id"]):
        if gid in first:
            uf.union(first[gid], idx)
        else:
            first[gid] = idx
    cross_label = 0
    if tau > 0:
        tree = BKTree()
        for idx in df.index:
            value = int(df.at[idx, "dhash64"])
            for other in tree.query(value, tau):
                cross_label += df.at[idx, "label"] != df.at[other, "label"]
                uf.union(idx, other)
            tree.add(value, idx)
    clusters: dict[int, list[int]] = {}
    for idx in df.index:
        clusters.setdefault(uf.find(idx), []).append(idx)
    leaking = set()
    for members in clusters.values():
        if len(members) > 1 and df.loc[members, "split"].nunique() > 1:
            leaking.update(df.loc[members].query("split == 'test'")["sample_id"])
    return leaking, int(cross_label)


def cmd_outcome(args) -> None:
    from sklearn.metrics import f1_score

    extra = set()
    if args.extra_exclusions:
        extra = set(pd.read_csv(args.extra_exclusions)["sample_id"].astype(str))
    metric_rows, comparison_rows = [], []
    for dataset in args.datasets:
        root = RUNS_ROOT / dataset
        selection = root / "selection" / "selection.json"
        prediction_paths = sorted((root / "test_evaluation").glob("*/seed_*/test_predictions.npz"))
        if not selection.exists() or not prediction_paths:
            print(f"{dataset}: no locked selection/test predictions yet, skipped")
            continue
        reference = json.loads(selection.read_text(encoding="utf-8"))["selected_model_id"]
        predictions = {path.parent.parent.name: np.load(path) for path in prediction_paths}
        df = _raw_manifest(dataset)
        for tau in args.taus:
            removed, cross_label = leaking_test_ids(df, tau)
            removed |= extra
            kept = {}
            for model_id, z in predictions.items():
                keep = ~np.isin(z["sample_ids"], list(removed))
                y, pred = z["y_true"][keep], z["logits"][keep].argmax(axis=1)
                labels = np.arange(z["logits"].shape[1])
                kept[model_id] = (z["sample_ids"][keep], y, pred)
                metric_rows.append({
                    "dataset": dataset, "tau": tau, "n_test_removed": int((~keep).sum()),
                    "cross_label_merges": cross_label, "model_id": model_id,
                    "is_selected": model_id == reference, "n_test": int(keep.sum()),
                    "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
                    "accuracy": float(np.mean(y == pred)),
                })
            ref_ids, ref_y, ref_pred = kept[reference]
            order_ref = np.argsort(ref_ids)
            tests = []
            for model_id, (ids, y, pred) in kept.items():
                if model_id == reference:
                    continue
                order = np.argsort(ids)
                if not np.array_equal(ids[order], ref_ids[order_ref]):
                    raise ValueError(f"{dataset}: test membership differs for {model_id}")
                tests.append({"dataset": dataset, "tau": tau, "reference": reference, "comparison": model_id,
                              **mcnemar_test(ref_y[order_ref], ref_pred[order_ref], pred[order])})
            for row, p_holm in zip(tests, holm_adjust([t["p_value"] for t in tests])):
                row["p_holm"] = p_holm
                row["significant_0_05"] = p_holm < 0.05
            comparison_rows.extend(tests)
        print(f"{dataset}: done ({len(args.taus)} tau values)")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(out / "tau_outcome_metrics.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(out / "tau_outcome_comparisons.csv", index=False)
    print(f"Wrote {out / 'tau_outcome_metrics.csv'} and {out / 'tau_outcome_comparisons.csv'}")


def main() -> None:
    global MANIFESTS_DIR, RUNS_ROOT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--manifests-dir", type=Path, default=MANIFESTS_DIR)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    bands = sub.add_parser("bands", help="Sample pairs per Hamming band for visual review")
    bands.add_argument("--datasets", nargs="+", default=DATASETS)
    bands.add_argument("--per-band", type=int, default=20)
    bands.add_argument("--seed", type=int, default=2026)
    precision = sub.add_parser("precision", help="Per-band precision from a filled review sheet")
    precision.add_argument("--review-csv", type=Path, default=OUTPUT_DIR / "band_review_pairs.csv")
    outcome = sub.add_parser("outcome", help="Re-evaluate test metrics and paired tests across tau")
    outcome.add_argument("--datasets", nargs="+", default=DATASETS)
    outcome.add_argument("--taus", nargs="+", type=int, default=DEFAULT_TAUS)
    outcome.add_argument("--extra-exclusions", type=Path,
                         help="CSV with a sample_id column of verified duplicates to remove at every tau")
    args = parser.parse_args()
    MANIFESTS_DIR, RUNS_ROOT = args.manifests_dir, args.runs_root
    args.output_dir.mkdir(parents=True, exist_ok=True)
    {"bands": cmd_bands, "precision": cmd_precision, "outcome": cmd_outcome}[args.command](args)


if __name__ == "__main__":
    main()
