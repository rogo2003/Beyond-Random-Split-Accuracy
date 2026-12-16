"""Baseline-tuning sensitivity, step 1 (reviewer request): validation-only tuning of the baselines from the
existing exhaustive proxy cache, at no training cost.

Four of the seven baselines use a backbone that is part of the 176-configuration search space
(MobileNetV3-Large-1.00, EfficientNet-Lite0, ShuffleNetV2-0.5, GhostNet-1.00). For these, every
(resolution, dropout) setting of the search space (4 x 4 = 16, the same grid the selected model was chosen from)
already has a proxy validation macro-F1 for each of the 8 search seeds (runs/<ds>/search/genotype_cache.jsonl;
each value is itself the median of 3 proxy repeats). The baselines were trained at a fixed 224 px / dropout 0.2.

For each baseline and dataset this script reports:
  * the proxy score of every setting (median over the 8 seeds), the rank of the fixed 224/0.2 setting among the 16;
  * the validation-best setting (highest median; ties broken by lower FLOPs, as in the selection rule);
  * the difference best minus fixed, the number of seeds in which the best setting beat the fixed one, and a
    two-sided Wilcoxon signed-rank p-value over the 8 paired seeds.
Uses validation data only (no test data). ResNet-18, MobileNetV2 and MobileViT-XXS are not in the search space;
their proxy scores for seeds 11, 29 and 47 come from tools/baseline_proxy_extra.py. Every baseline is analysed on
these three common seeds ("common3"), and the four in-space baselines also on all eight ("all8").

Writes audits/tau8/baseline_tuning/proxy_grid.csv and proxy_best.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits" / "tau8" / "baseline_tuning"
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
BASELINES_IN_SPACE = ["mobilenetv3_large_100", "tf_efficientnet_lite0", "shufflenet_v2_x0_5", "ghostnet_100"]
EXTRA_BACKBONES = ["resnet18", "mobilenet_v2", "mobilevit_xxs"]  # tools/baseline_proxy_extra.py, seeds 11/29/47
COMMON_SEEDS = [11, 29, 47]
FIXED = (224, 0.2)


def _read(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)["result"]
                if r.get("build_failed"):
                    raise ValueError(f"{path}: build failed for {r['genotype_id']}: {r.get('error')}")
                rows.append({k: r[k] for k in ("backbone", "resolution", "dropout", "search_seed", "params_m",
                                               "flops_m", "proxy_macro_f1_median")})
    return rows


def load(ds: str) -> pd.DataFrame:
    return pd.DataFrame(_read(ROOT / "runs" / ds / "search" / "genotype_cache.jsonl")
                        + _read(OUT / f"proxy_cache_{ds}.jsonl"))


def analyse(c: pd.DataFrame, ds: str, bb: str, seeds_label: str):
    n_seeds = c.search_seed.nunique()
    g = c.groupby(["resolution", "dropout"]).agg(
        proxy_median=("proxy_macro_f1_median", "median"), proxy_min=("proxy_macro_f1_median", "min"),
        proxy_max=("proxy_macro_f1_median", "max"), flops_m=("flops_m", "first"),
        params_m=("params_m", "first")).reset_index()
    g = g.sort_values(["proxy_median", "flops_m"], ascending=[False, True]).reset_index(drop=True)
    g["rank"] = np.arange(1, len(g) + 1)
    g.insert(0, "seeds", seeds_label)
    g.insert(0, "backbone", bb)
    g.insert(0, "dataset", ds)
    best = g.iloc[0]
    fixed = g[(g.resolution == FIXED[0]) & np.isclose(g.dropout, FIXED[1])].iloc[0]
    per_seed = c.pivot_table(index="search_seed", columns=["resolution", "dropout"], values="proxy_macro_f1_median")
    b, f = per_seed[(best.resolution, best.dropout)], per_seed[(FIXED[0], FIXED[1])]
    same = best.resolution == FIXED[0] and np.isclose(best.dropout, FIXED[1])
    return g, {
        "dataset": ds, "backbone": bb, "seeds": seeds_label, "n_seeds": n_seeds,
        "fixed_rank_of_16": int(fixed["rank"]), "fixed_proxy_median": fixed.proxy_median,
        "best_resolution": int(best.resolution), "best_dropout": best.dropout,
        "best_proxy_median": best.proxy_median, "best_minus_fixed": best.proxy_median - fixed.proxy_median,
        "best_is_fixed": bool(same),
        "seeds_best_beats_fixed": int((b > f).sum()), "seeds_tied": int((b == f).sum()),
        "wilcoxon_p": 1.0 if same or (b == f).all() else float(wilcoxon(b, f).pvalue),
        "seed_sd_fixed": float(f.std()), "best_flops_m": best.flops_m, "fixed_flops_m": fixed.flops_m,
        "spread_of_16_medians": g.proxy_median.max() - g.proxy_median.min(),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grid_rows, best_rows = [], []
    for ds in DATASETS:
        cache = load(ds)
        for bb in BASELINES_IN_SPACE + EXTRA_BACKBONES:
            c = cache[cache.backbone == bb]
            if c.empty:
                continue
            complete = c.groupby(["resolution", "dropout"]).search_seed.nunique()
            if len(complete) < 16:
                print(f"{ds} {bb}: incomplete ({len(c)} scores), skipped")
                continue
            # all 8 search seeds where cached (the four in-space baselines), and the 3 seeds common to all 7
            if bb in BASELINES_IN_SPACE and complete.eq(8).all():
                g, row = analyse(c, ds, bb, "all8")
                grid_rows.append(g); best_rows.append(row)
            c3 = c[c.search_seed.isin(COMMON_SEEDS)]
            if c3.groupby(["resolution", "dropout"]).search_seed.nunique().eq(len(COMMON_SEEDS)).all() and                     c3.groupby(["resolution", "dropout"]).size().eq(len(COMMON_SEEDS)).all():
                g, row = analyse(c3, ds, bb, "common3")
                grid_rows.append(g); best_rows.append(row)
    pd.concat(grid_rows).to_csv(OUT / "proxy_grid.csv", index=False)
    best = pd.DataFrame(best_rows)
    best.to_csv(OUT / "proxy_best.csv", index=False)
    pd.set_option("display.width", 250)
    print(best.drop(columns=["best_flops_m", "fixed_flops_m"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
