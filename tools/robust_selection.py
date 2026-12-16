"""Robustness-aware model selection on validation data (secondary analysis).

The primary selection picks the eligible configuration with the highest median validation macro-F1
on clean images. Because the selected model then ranked among the least robust on the test split,
this analysis asks whether adding corruption robustness to the selection criterion, still using
validation data only, would have chosen a compact model that is more robust on the test split.

Two phases, run in this order:

``validate``  For every seed of every eligible configuration (same deployment limits as the primary
              selection), validation macro-F1 on clean images and under the eight corruptions at
              five severities of tools/robustness_eval.py (identical corruption code and seeds).
              Rule, fixed before any test result of a new model is computed: the configuration with
              the highest median (over seeds) mean corrupted validation macro-F1; within it, the seed
              with the highest mean corrupted validation macro-F1 (ties: clean macro-F1, seed).
              Writes validation_robustness.csv and robust_selection.json. Reads no test images.
``test``      Requires robust_selection.json. Evaluates the robust-selected checkpoint on the test
              split, clean and corrupted, and compares it with the primary selection and the
              baselines using the stored test predictions of tools/robustness_eval.py: clean
              macro-F1, mean corrupted macro-F1, mCE (ResNet-18 reference) and its rank, exact
              McNemar test on clean predictions and a paired bootstrap interval for the difference
              in mean corrupted macro-F1 against the primary selection.

Writes under audits/tau8/robust_selection/<dataset>/.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from robustness_eval import (REFERENCE_BACKBONE, SEVERITY, WORKING_SHORT_SIDE, _fast_macro_f1,  # noqa: E402
                             _predict, _rng, _summarize, _working_copy, corrupt)

OUTPUT_DIR = ROOT / "audits" / "tau8" / "robust_selection"
SEVERITIES = [1, 2, 3, 4, 5]


def _load(checkpoint_path: str, device):
    import torch

    from data import build_transforms
    from model_factory import build_from_spec
    from model_spec import ModelSpec

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    spec = ModelSpec.from_dict(checkpoint["model_spec"])
    model = build_from_spec(spec, len(checkpoint["class_to_idx"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return {"model": model.to(device).eval(), "transform": build_transforms(spec.resolution, train=False),
            "class_to_idx": checkpoint["class_to_idx"], "resolution": spec.resolution}


def _split(dataset: str, split: str) -> pd.DataFrame:
    from data import load_manifest

    m = load_manifest(ROOT / "data" / "manifests" / f"{dataset}.csv", verify_paths=False)
    return m[m["include"] & (m["split"] == split)].sort_values("sample_id").reset_index(drop=True)


def _per_condition(entries: dict, frame: pd.DataFrame, device) -> tuple[pd.DataFrame, dict]:
    """Macro-F1 of every entry on clean and corrupted images. As in tools/robustness_eval.py with
    --geometry per_resolution, each input resolution gets a working copy at its evaluation short side
    (so clean images equal those of the locked evaluation) and pixel-based corruption parameters are
    scaled to it; corrupted images are generated once per condition and resolution."""
    first = next(iter(entries.values()))
    class_to_idx = first["class_to_idx"]
    y = frame["label"].map(class_to_idx).to_numpy()
    n_classes = len(class_to_idx)
    sides = {k: int(round(e["resolution"] * 1.14)) for k, e in entries.items()}
    copies = {side: [_working_copy(p, side) for p in frame["path"]] for side in set(sides.values())}
    rows, preds = [], {k: {} for k in entries}
    conditions = [("clean", 0)] + [(c, s) for c in SEVERITY for s in SEVERITIES]
    for corruption, severity in conditions:
        images = copies if corruption == "clean" else {
            side: [corrupt(img, corruption, severity, _rng(sid, corruption, severity), side / WORKING_SHORT_SIDE)
                   for img, sid in zip(copy, frame["sample_id"])] for side, copy in copies.items()}
        for key, entry in entries.items():
            pred = _predict(entry, images[sides[key]], device)
            preds[key][(corruption, severity)] = pred
            rows.append({"key": key, "corruption": corruption, "severity": severity,
                         "macro_f1": _fast_macro_f1(y, pred, n_classes)})
        print(f"  {corruption} s{severity} done", flush=True)
    return pd.DataFrame(rows), {"y": y, "n_classes": n_classes, "preds": preds}


def cmd_validate(args) -> None:
    import torch

    from select_model import load_all_seeds_runs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.output_dir / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    primary = json.loads((ROOT / "runs" / args.dataset / "selection" / "selection.json").read_text(encoding="utf-8"))
    cand = pd.read_csv(ROOT / "runs" / args.dataset / "selection" / "selection.candidates.csv")
    eligible = cand[cand["eligible"]]
    runs = load_all_seeds_runs(ROOT / "runs" / args.dataset / "final")
    runs = runs[runs["model_id"].isin(eligible["model_id"])].reset_index(drop=True)
    entries = {f"{r.model_id}|{int(r.seed)}": _load(r.checkpoint, device) for r in runs.itertuples()}
    print(f"{args.dataset}: {len(eligible)} eligible configurations, {len(entries)} checkpoints", flush=True)
    per, _ = _per_condition(entries, _split(args.dataset, "val"), device)
    clean = per[per.corruption == "clean"].set_index("key")["macro_f1"]
    corrupted = per[per.corruption != "clean"].groupby("key")["macro_f1"].mean()
    table = runs[["model_id", "seed", "checkpoint", "val_macro_f1", "params_m", "flops_m", "checkpoint_size_mb"]].copy()
    keys = [f"{m}|{int(s)}" for m, s in zip(table.model_id, table.seed)]
    table["val_clean_macro_f1_recomputed"] = [clean[k] for k in keys]
    table["val_mean_corrupted_macro_f1"] = [corrupted[k] for k in keys]
    table.to_csv(out / "validation_robustness.csv", index=False)
    per.to_csv(out / "validation_per_condition.csv", index=False)

    config = table.groupby("model_id").agg(val_corrupted_median=("val_mean_corrupted_macro_f1", "median"),
                                           val_clean_median=("val_macro_f1", "median"),
                                           flops_m=("flops_m", "first"), params_m=("params_m", "first")).reset_index()
    config = config.sort_values(["val_corrupted_median", "val_clean_median", "flops_m"], ascending=[False, False, True])
    chosen = config.iloc[0]
    seeds = table[table.model_id == chosen.model_id].sort_values(
        ["val_mean_corrupted_macro_f1", "val_macro_f1", "seed"], ascending=[False, False, True])
    seed = seeds.iloc[0]
    choice = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data_used": "validation split only (clean and corrupted); no test image was read in this phase",
        "rule": "highest median (over seeds) mean corrupted validation macro-F1 among the eligible configurations "
                "of the primary selection; seed: highest mean corrupted validation macro-F1 (ties: clean, seed)",
        "corruptions": list(SEVERITY), "severities": SEVERITIES,
        "robust_model_id": chosen.model_id, "robust_seed": int(seed.seed), "robust_checkpoint": seed.checkpoint,
        "robust_val_corrupted_median": float(chosen.val_corrupted_median),
        "robust_val_clean_median": float(chosen.val_clean_median),
        "primary_model_id": primary["selected_model_id"], "primary_seed": primary["selected_seed"],
        "primary_checkpoint": primary["selected_checkpoint"],
        "same_as_primary": chosen.model_id == primary["selected_model_id"] and int(seed.seed) == int(primary["selected_seed"]),
        "configurations": config.to_dict(orient="records"),
    }
    (out / "robust_selection.json").write_text(json.dumps(choice, indent=2, default=str), encoding="utf-8")
    print(config.round(4).to_string(index=False))
    print(f"robust choice: {chosen.model_id} seed {int(seed.seed)} (primary: {primary['selected_model_id']} seed {primary['selected_seed']})")


def cmd_test(args) -> None:
    import torch
    from scipy.stats import binomtest

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.output_dir / args.dataset
    choice_path = out / "robust_selection.json"
    if not choice_path.exists():
        raise SystemExit("Run the validate phase first: the choice must be fixed before the test split is used")
    choice = json.loads(choice_path.read_text(encoding="utf-8"))
    stored = np.load(args.robustness_dir / f"predictions_{args.dataset}.npz", allow_pickle=True)  # own file; sample_ids are strings
    test = _split(args.dataset, "test")
    if list(stored["sample_ids"]) != list(test["sample_id"]):
        raise SystemExit("Stored robustness predictions do not match the current test split")
    y = stored["y_true"]
    entry = _load(choice["robust_checkpoint"], device)
    per, aux = _per_condition({"robust": entry}, test, device)
    if not np.array_equal(aux["y"], y):
        raise SystemExit("Label encoding differs from the stored predictions")
    n_classes = aux["n_classes"]
    new_preds = aux["preds"]["robust"]

    # every model (8 locked + robust choice) on identical images -> same mCE computation as robustness_eval
    model_ids = sorted({k.split("|")[0] for k in stored.files if "|" in k})
    rows = []
    for mid in model_ids:
        for key in [k for k in stored.files if k.startswith(mid + "|")]:
            _, c, s = key.split("|")
            rows.append({"dataset": args.dataset, "model_id": mid, "corruption": c, "severity": int(s),
                         "macro_f1": _fast_macro_f1(y, stored[key], n_classes), "flip_rate": np.nan})
    robust_id = f"robust__{choice['robust_model_id']}"
    for (c, s), pred in new_preds.items():
        rows.append({"dataset": args.dataset, "model_id": robust_id, "corruption": c, "severity": s,
                     "macro_f1": _fast_macro_f1(y, pred, n_classes), "flip_rate": np.nan})
    summary = _summarize(pd.DataFrame(rows))
    primary_id = choice["primary_model_id"]
    locked = summary[summary.model_id != robust_id]
    summary["mce_rank_if_replacing_primary"] = np.nan
    pool = pd.concat([locked[locked.model_id != primary_id], summary[summary.model_id == robust_id]])
    pool = pool.assign(rank=pool.mce.rank(method="min"))
    summary.loc[summary.model_id == robust_id, "mce_rank_if_replacing_primary"] = float(pool.loc[pool.model_id == robust_id, "rank"].iloc[0])
    primary_rank = float(locked.assign(rank=locked.mce.rank(method="min")).set_index("model_id").loc[primary_id, "rank"])
    summary.to_csv(out / "test_summary.csv", index=False)

    # paired comparisons with the primary selection
    clean_new, clean_old = new_preds[("clean", 0)], stored[f"{primary_id}|clean|0"]
    b = int(((clean_new == y) & (clean_old != y)).sum()); c = int(((clean_new != y) & (clean_old == y)).sum())
    p_mcnemar = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    conditions = [k for k in new_preds if k[0] != "clean"]
    rng = np.random.default_rng(2026)
    n = len(y)

    def mean_f1(get, idx):
        return float(np.mean([_fast_macro_f1(y[idx], get(k)[idx], n_classes) for k in conditions]))

    new_get = lambda k: new_preds[k]  # noqa: E731
    old_get = lambda k: stored[f"{primary_id}|{k[0]}|{k[1]}"]  # noqa: E731
    point = mean_f1(new_get, np.arange(n)) - mean_f1(old_get, np.arange(n))
    diffs = []
    for _ in range(args.n_bootstrap):
        idx = rng.integers(0, n, n)
        diffs.append(mean_f1(new_get, idx) - mean_f1(old_get, idx))
    s_new = summary.set_index("model_id").loc[robust_id]; s_old = summary.set_index("model_id").loc[primary_id]
    result = {
        "dataset": args.dataset, "robust_model_id": choice["robust_model_id"], "robust_seed": choice["robust_seed"],
        "primary_model_id": primary_id, "primary_seed": choice["primary_seed"], "same_as_primary": choice["same_as_primary"],
        "robust_test_clean_macro_f1": float(s_new.clean_macro_f1), "primary_test_clean_macro_f1": float(s_old.clean_macro_f1),
        "robust_test_mean_corrupted_macro_f1": float(s_new.mean_corrupted_macro_f1),
        "primary_test_mean_corrupted_macro_f1": float(s_old.mean_corrupted_macro_f1),
        "robust_mce": float(s_new.mce), "primary_mce": float(s_old.mce),
        "robust_mce_rank_of_8": float(s_new.mce_rank_if_replacing_primary), "primary_mce_rank_of_8": primary_rank,
        "clean_mcnemar_robust_only_correct": b, "clean_mcnemar_primary_only_correct": c, "clean_mcnemar_p": p_mcnemar,
        "corrupted_difference": point, "corrupted_difference_ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
        "reference_backbone": REFERENCE_BACKBONE,
    }
    (out / "test_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=["validate", "test"])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--robustness-dir", type=Path, default=ROOT / "audits" / "tau8" / "robustness",
                        help="Stored test predictions of tools/robustness_eval.py, run with --geometry per_resolution")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()
    {"validate": cmd_validate, "test": cmd_test}[args.phase](args)


if __name__ == "__main__":
    main()
