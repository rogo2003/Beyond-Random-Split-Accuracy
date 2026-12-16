"""Generate the Results tables and in-text numbers of tea.tex from the result files.

Every number in the Results comes from here, never typed by hand. Re-run after any dataset
finishes; datasets without results appear as "pending" (macro \\pending), so nothing is missed
silently. Writes:

  tables/results_macros.tex        \\newcommand macros for in-text numbers (\\res<DS><Key>)
  tables/res_before_after.tex      test macro-F1, initial vs final manifests, every model
  tables/res_comparison.tex        selected vs baselines: paired difference, McNemar-Holm, TOST
  tables/res_transfer.tex          transfer to the other study datasets and external datasets
  tables/res_robust_shortcut.tex   corruption robustness and background shortcut test
  tables/res_xai.tex               Grad-CAM++ faithfulness vs random maps, lesion localization
  tables/res_sanity.tex            Adebayo et al. (2018) model- and data-randomization sanity checks
  tables/res_edge.tex              LiteRT variants, parity, deployed model, phone latency
  tables/res_literature.tex        published results on the same datasets vs this study (initial / final)
  tables/res_search_algorithms.tex 7 search algorithms replayed on the completed configuration space
  tables/res_reference.tex         large pretrained reference models (linear probes) vs the study models

Sources: runs/<ds>/ (final), runs_tau0/<ds>/ (initial), audits/tau8/ (incl. sanity/), runs/export/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tables"
R8 = ROOT / "audits" / "tau8"
# Group-aware (class-stratified duplicate-group) bootstrap re-analysis of the locked test predictions
# (tools/group_aware_stats.py). It replaces the image-level intervals in every table and macro built from
# test_summary.csv / paired_comparisons.csv; the image-level values are kept in *_iid columns.
GA8 = R8 / "group_aware"
GA0 = ROOT / "audits" / "tau0" / "group_aware"
# (macro key, name shown in tables): the codes are defined in tea.tex and in table captions via \dsabbr
DS = {"tea_leaf_disease": ("TLD", "TLD"), "tealeafbd": ("BD", "BD"), "sri_lankan": ("SL", "SL")}
NAMES = {"ghostnet_100": "GhostNet-1.0", "mobilenet_v2": "MobileNetV2", "mobilenetv3_large_100": "MobileNetV3-L",
         "mobilevit_xxs": "MobileViT-XXS", "resnet18": "ResNet-18", "shufflenet_v2_x0_5": "ShuffleNetV2-0.5",
         "tf_efficientnet_lite0": "EfficientNet-Lite0"}
BASELINES = list(NAMES)
PENDING = "\\pending"
macros: dict[str, str] = {}
# All phone latencies come from ONE pinned session of all 30 models (run_phone_session.sh, 14 Oct). The 13 Oct
# TLD+BD session is superseded: re-measured on 14 Oct, its baselines ran 25-35 % slower than the same files,
# while its selected models matched (runs/export/_latency_recheck_2026-10-14).
_SESSION_CSV = ROOT / "runs" / "export" / "android_session_2026-10-14_all" / "latency_summary.csv"
SESSION = pd.read_csv(_SESSION_CSV, index_col="model_id") if _SESSION_CSV.exists() else None
# Second phone (16 Nov 2026): Samsung Galaxy A54 5G (Exynos 1380), the same 30 model files in the same order and
# protocol (run_phone_session.sh, cpu6-7 = two of its four Cortex-A78 cores). Macros for it end in "Gal".
_SESSION_GAL_DIR = ROOT / "runs" / "export" / "android_session_2026-11-16_samsung_a54"
SESSION_GAL = (pd.read_csv(_SESSION_GAL_DIR / "latency_summary.csv", index_col="model_id")
               if (_SESSION_GAL_DIR / "latency_summary.csv").exists() else None)


def session_round_agreement(session_dir: Path, threads: int = 2) -> tuple[float, float] | None:
    """Median and maximum relative difference (%) between the two interleaved rounds of a phone session."""
    diffs = []
    for r1 in sorted((session_dir / "round1").glob("*/android_benchmark.json")):
        r2 = session_dir / "round2" / r1.parent.name / "android_benchmark.json"
        if not r2.exists():
            continue
        a, b = ({x["threads"]: x["inference_p50_ms"] for x in json.loads(p.read_text())["benchmarks"]} for p in (r1, r2))
        if threads in a and threads in b:
            diffs.append(abs(a[threads] - b[threads]) / min(a[threads], b[threads]) * 100)
    return (float(np.median(diffs)), float(max(diffs))) if diffs else None


def f(x, d=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return PENDING
    text = f"{abs(x):.{d}f}"
    # Typographic minus in running text (a plain hyphen otherwise); "-0.000" prints as 0.000.
    return "\\ensuremath{-}" + text if x < 0 and float(text) != 0 else text


def pcmp(p: float) -> str:
    """Relation and value for math mode, used as $p \res...$: '= 0.53', '= 0.046' or '< 0.001'.
    Three decimals below 0.1, so that values near 0.05 are not rounded onto the threshold."""
    return f"= {p:.2f}" if p >= 0.1 else (f"= {p:.3f}" if p >= 0.001 else "< 0.001")


def macro(ds_key: str, key: str, value) -> None:
    macros[f"res{DS[ds_key][0]}{key}"] = value if isinstance(value, str) else f(value)


def short(model_id: str) -> str:
    m = model_id.replace("baseline__", "")
    for k, v in NAMES.items():
        if m.startswith(k + "_r"):
            return v
    return m


def selected_label(model_id: str) -> str:
    """e.g. shufflenet_v2_x1_0_r160_d0.3 -> ShuffleNetV2-1.0 (160 px, dropout 0.3)."""
    import re
    m = re.match(r"(.+)_r(\d+)_d([\d.]+)$", model_id)
    if not m:
        return model_id
    name = (m.group(1).replace("shufflenet_v2_x", "ShuffleNetV2-").replace("mobilenetv3_small_", "MobileNetV3-S-")
            .replace("mobilenetv3_large_", "MobileNetV3-L-").replace("ghostnet_", "GhostNet-")
            .replace("tf_efficientnet_lite", "EfficientNet-Lite").replace("_", "."))
    name = name.replace("-050", "-0.50").replace("-075", "-0.75").replace("-100", "-1.00")
    return f"{name} ({m.group(2)}\\,px, dropout {m.group(3)})"


def local_path(recorded) -> Path:
    """Run records store absolute paths of the machine that produced them. Map such a path into this project
    (the part from runs/, runs_tau0/ or audits/ on), so the generator also works on an unpacked replication package."""
    p = Path(str(recorded))
    if p.exists():
        return p
    parts = p.parts if "\\" not in str(recorded) else Path(str(recorded).replace("\\", "/")).parts
    for anchor in ("runs", "runs_tau0", "audits"):
        if anchor in parts:
            return ROOT.joinpath(*parts[parts.index(anchor):])
    return p


def read_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def apply_group_aware(run: dict, ga_dir: Path, ds: str) -> dict:
    """Replace the image-level bootstrap intervals of a loaded run by the class-stratified group bootstrap."""
    mc_path, pc_path = ga_dir / "model_cis.csv", ga_dir / "paired_comparisons.csv"
    if run is None or run["test"] is None or not mc_path.exists():
        return run
    mc = pd.read_csv(mc_path)
    mc = mc[mc.dataset == ds].set_index("model_id")
    t = run["test"].copy()
    if not set(t.model_id) <= set(mc.index):
        raise ValueError(f"{ds}: group-aware results do not cover all evaluated models")
    gap = (t.raw_macro_f1 - t.model_id.map(mc.macro_f1)).abs().max()
    if gap > 1e-9:
        raise ValueError(f"{ds}: group-aware point estimates differ from test_summary.csv ({gap})")
    t["raw_macro_f1_ci_low_iid"], t["raw_macro_f1_ci_high_iid"] = t.raw_macro_f1_ci_low, t.raw_macro_f1_ci_high
    t["raw_macro_f1_ci_low"] = t.model_id.map(mc.macro_f1_ci95_low_group_strat)
    t["raw_macro_f1_ci_high"] = t.model_id.map(mc.macro_f1_ci95_high_group_strat)
    run["test"] = t
    if run["pairs"] is not None and pc_path.exists():
        pc = pd.read_csv(pc_path)
        pc = pc[pc.dataset == ds].set_index("comparison")
        pr = run["pairs"].copy()
        pr["macro_f1_ci_low_iid"], pr["macro_f1_ci_high_iid"] = pr.macro_f1_ci_low, pr.macro_f1_ci_high
        pr["macro_f1_ci_low"] = pr.comparison.map(pc.ci95_low_group_strat)
        pr["macro_f1_ci_high"] = pr.comparison.map(pc.ci95_high_group_strat)
        pr["p_clustered_holm"] = pr.comparison.map(pc.p_clustered_mcnemar_holm)
        run["pairs"] = pr
    return run


def load_run(root: Path, ds: str):
    sel_path = root / ds / "selection" / "selection.json"
    if not sel_path.exists():
        return None
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    return {"sel": sel, "test": read_csv(root / ds / "statistics" / "test_summary.csv"),
            "pairs": read_csv(root / ds / "statistics" / "paired_comparisons.csv"),
            "fidelity": json.loads((root / ds / "statistics" / "proxy_fidelity.json").read_text())
            if (root / ds / "statistics" / "proxy_fidelity.json").exists() else None,
            "search": json.loads((root / ds / "search" / "aggregate" / "aggregate_search_report.json").read_text())
            if (root / ds / "search" / "aggregate" / "aggregate_search_report.json").exists() else None}


def row_of(test: pd.DataFrame, key: str):
    """key: baseline short id, or 'selected'."""
    if key == "selected":
        r = test[test.role == "searched"]
    else:
        r = test[test.model_id.str.replace("baseline__", "").str.startswith(key + "_r")]
    return r.iloc[0] if len(r) else None


# ---------------------------------------------------------------- 4.2 before / after
def table_before_after(final: dict, initial: dict) -> str:
    lines = ["\\begin{tabular}{l" + "rr" * len(DS) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{DS[d][1]}}}}}" for d in DS) + " \\\\",
             " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(DS))),
             "\\textbf{Model} & " + " & ".join("Final F1 (95\\% CI) & $\\Delta$" for _ in DS) + " \\\\", "\\midrule"]
    for key in BASELINES + ["selected"]:
        cells = []
        for d in DS:
            fin, ini = final.get(d), initial.get(d)
            r8 = row_of(fin["test"], key) if fin else None
            r0 = row_of(ini["test"], key) if ini else None
            if r8 is None:
                cells += [PENDING, ""]
                continue
            cells.append(f"{r8.raw_macro_f1:.3f} ({r8.raw_macro_f1_ci_low:.3f}--{r8.raw_macro_f1_ci_high:.3f})")
            cells.append(f"${r8.raw_macro_f1 - r0.raw_macro_f1:+.3f}$" if r0 is not None else PENDING)
        label = "Selected model$^{a}$" if key == "selected" else NAMES[key]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    for d in DS:
        fin, ini = final.get(d), initial.get(d)
        if not fin:
            continue
        t8, t0 = fin["test"], ini["test"] if ini else None
        sel = row_of(t8, "selected")
        macro(d, "SelModel", selected_label(fin["sel"]["selected_model_id"]))
        summ = fin["sel"]["selected_model_summary"]
        macro(d, "SelParams", f(summ["params_m"], 2)); macro(d, "SelFlops", f(summ["flops_m"], 0))
        macro(d, "SelSizeMB", f(summ["checkpoint_size_mb"], 2))
        macro(d, "SelFone", sel.raw_macro_f1); macro(d, "SelFoneLo", sel.raw_macro_f1_ci_low); macro(d, "SelFoneHi", sel.raw_macro_f1_ci_high)
        base = t8[t8.role == "baseline"]
        macro(d, "BaseFoneMin", base.raw_macro_f1.min()); macro(d, "BaseFoneMax", base.raw_macro_f1.max())
        if t0 is not None:
            j = t8.assign(k=t8.model_id.str.replace("baseline__", "")).merge(
                t0.assign(k=t0.model_id.str.replace("baseline__", "")), on="k", suffixes=("", "_0"))
            delta = j.raw_macro_f1 - j.raw_macro_f1_0
            sel0 = row_of(t0, "selected")
            deltas = list(delta) + [sel.raw_macro_f1 - sel0.raw_macro_f1]
            macro(d, "DropMin", -max(deltas)); macro(d, "DropMax", -min(deltas))
            macro(d, "AbsChangeMax", max(abs(x) for x in deltas))
            macro(d, "InitFoneMin", t0.raw_macro_f1.min()); macro(d, "InitFoneMax", t0.raw_macro_f1.max())
            macro(d, "InitSelModel", selected_label(ini["sel"]["selected_model_id"]))
        macro(d, "NTest", str(len(np.load(local_path(sel.predictions))["y_true"])) if local_path(sel.predictions).exists() else PENDING)
    return "\n".join(lines)


# ---------------------------------------------------------------- 4.3 search / proxy, 4.4 comparison
def search_and_comparison(final: dict) -> str:
    tost = read_csv(GA8 / "paired_comparisons.csv")  # group-aware TOST: 90% and Bonferroni (98.6%) intervals
    pre = read_csv(R8 / "secondary" / "pretraining_sensitivity.csv")
    seeds = read_csv(R8 / "secondary" / "all_seed_test_summary.csv")
    lines = ["\\begin{tabular}{l l r c c c c c}", "\\toprule",
             "\\textbf{Dataset} & \\textbf{Baseline} & \\textbf{$\\Delta$F1} & \\textbf{95\\% CI} & "
             "\\textbf{McNemar $p_{\\mathrm{Holm}}$} & \\textbf{TOST 90\\% CI} & \\textbf{Bonferroni 98.6\\% CI} & "
             "\\textbf{Equiv.\\ ($\\delta$=0.02)$^{a}$} \\\\", "\\midrule"]
    for d in DS:
        fin = final.get(d)
        if not fin or fin["pairs"] is None:
            lines.append(f"{DS[d][1]} & \\multicolumn{{7}}{{c}}{{{PENDING}}} \\\\"); lines.append("\\midrule")
            continue
        p = fin["pairs"].copy()
        p["b"] = p.comparison.map(short)
        t = tost[tost.dataset == d].assign(b=lambda x: x.comparison.map(short)) if tost is not None else None
        for i, r in enumerate(p.sort_values("b").itertuples()):
            tr = t[t.b == r.b].iloc[0] if t is not None and (t.b == r.b).any() else None
            tc = f"${tr.ci90_low_group_strat:+.3f}$ to ${tr.ci90_high_group_strat:+.3f}$" if tr is not None else PENDING
            tb = f"${tr.ci_bonf_low_group_strat:+.3f}$ to ${tr.ci_bonf_high_group_strat:+.3f}$" if tr is not None else PENDING
            yn = lambda v: "yes" if v else "no"  # noqa: E731
            te = (f"{yn(tr['equiv90_group_strat_d0.02'])} / {yn(tr['equivbonf_group_strat_d0.02'])}"
                  if tr is not None else PENDING)
            lines.append(f"{DS[d][1] if i == 0 else ''} & {r.b} & ${r.macro_f1_difference:+.3f}$ & "
                         f"${r.macro_f1_ci_low:+.3f}$ to ${r.macro_f1_ci_high:+.3f}$ & {r.p_holm:.3f} & {tc} & {tb} & {te} \\\\")
        lines.append("\\midrule")
        macro(d, "NSig", str(int(p.significant_0_05.sum())))
        if "p_clustered_holm" in p:
            macro(d, "NSigClustered", str(int((p.p_clustered_holm < 0.05).sum())))
            macro(d, "ClusteredPMin", f(p.p_clustered_holm.min(), 2))
        macro(d, "DiffMin", p.macro_f1_difference.min()); macro(d, "DiffMax", p.macro_f1_difference.max())
        if t is not None and len(t):
            for delta in ("0.01", "0.02", "0.03"):
                word = {"0.01": "One", "0.02": "Two", "0.03": "Three"}[delta]
                macro(d, "NEquiv" + word, str(int(t[f"equiv90_group_strat_d{delta}"].sum())))
                macro(d, "NEquivBonf" + word, str(int(t[f"equivbonf_group_strat_d{delta}"].sum())))
                macro(d, "NEquivIid" + word, str(int(t[f"equiv90_iid_d{delta}"].sum())))
        s = fin["search"]
        if s:
            c = s["search_algorithm_comparison"]
            macro(d, "HvNsga", c["mean_hv_nsga2"]); macro(d, "HvRandom", c["mean_hv_random"]); macro(d, "HvP", f(c["wilcoxon_one_sided_p"], 2))
            macro(d, "NUniqueConfigs", str(s.get("n_unique_configurations", PENDING))); macro(d, "ParetoSize", str(s.get("consolidated_pareto_size", PENDING)))
        # unique configurations evaluated per NSGA-II run (random search is matched to the same number)
        runs = sorted((ROOT / "runs" / d / "search" / "nsga2").glob("seed_*/full_search_history.csv"))
        if runs:
            n = [pd.read_csv(p).genotype_id.nunique() for p in runs]
            macro(d, "SearchUniqueMin", str(min(n))); macro(d, "SearchUniqueMax", str(max(n)))
        if fin["fidelity"]:
            macro(d, "ProxyRho", fin["fidelity"]["spearman_rho"], ); macro(d, "ProxyTau", fin["fidelity"]["kendall_tau"])
            macro(d, "ProxyN", str(fin["fidelity"]["n_candidates"]))
        if pre is not None and (pre.dataset == d).any():
            r = pre[pre.dataset == d].iloc[0]
            macro(d, "ProxyRhoPretrained", r.spearman_pretrained_only); macro(d, "RandomInitOnPareto", str(int(r.random_init_on_pareto)))
        if seeds is not None and (seeds.dataset == d).any():
            sd = seeds[seeds.dataset == d]
            ss = sd[sd.model_id == fin["sel"]["selected_model_id"]]
            if len(ss):
                macro(d, "SelSeedMean", ss.test_macro_f1_mean.iloc[0]); macro(d, "SelSeedSd", ss.test_macro_f1_sd.iloc[0])
                macro(d, "SelSeedMin", ss.test_macro_f1_min.iloc[0]); macro(d, "SelSeedMax", ss.test_macro_f1_max.iloc[0])
        st = read_csv(GA8 / "seed_table.csv")
        if st is not None and (st.dataset == d).any():
            ss = st[(st.dataset == d) & st.is_selected]
            if len(ss):
                macro(d, "SelSeedMedian", ss.seed_median.iloc[0])
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines)


# ---------------------------------------------------------------- 4.5 transfer
def table_transfer() -> str:
    r = read_csv(R8 / "external" / "transfer_results.csv")
    c = read_csv(R8 / "external" / "transfer_comparisons.csv")
    tnames = {**{k: v[1] for k, v in DS.items()}, "tea_sickness_kenya": "Kenya$^{e}$", "tealeafdiseasebd": "TeaLeafDiseaseBD$^{e}$"}
    lines = ["\\begin{tabular}{l l r r r c c}", "\\toprule",
             "\\textbf{Source} & \\textbf{Target} & \\textbf{Images} & \\textbf{In-domain} & \\textbf{Selected} & "
             "\\textbf{Baselines (range)} & \\textbf{Sel. worse / better} \\\\", "\\midrule"]
    for d in DS:
        g = r[r.source == d] if r is not None else pd.DataFrame()
        if g.empty:
            lines.append(f"{DS[d][1]} & \\multicolumn{{6}}{{c}}{{{PENDING}}} \\\\"); lines.append("\\midrule")
            continue
        gaps = []
        for i, (t, h) in enumerate(g.groupby("target", sort=False)):
            sel = h[h.is_selected.astype(str).str.lower() == "true"].iloc[0]; base = h[h.is_selected.astype(str).str.lower() != "true"]
            cc = c[(c.source == d) & (c.target == t)]
            worse = int(((cc.p_holm < 0.05) & (cc.macro_f1_difference < 0)).sum()); better = int(((cc.p_holm < 0.05) & (cc.macro_f1_difference > 0)).sum())
            gaps += list(h.transfer_gap)
            lines.append(f"{DS[d][1] if i == 0 else ''} & {tnames.get(t, t)} & {int(sel.n_target_images):,} & {sel.in_domain_macro_f1_same_classes:.3f} & "
                         f"{sel.target_macro_f1:.3f} & {base.target_macro_f1.min():.3f}--{base.target_macro_f1.max():.3f} & {worse} / {better} \\\\")
        lines.append("\\midrule")
        cs = c[c.source == d]
        macro(d, "TransferGapMin", min(gaps)); macro(d, "TransferGapMax", max(gaps))
        macro(d, "TransferSelWorse", str(int(((cs.p_holm < 0.05) & (cs.macro_f1_difference < 0)).sum())))
        macro(d, "TransferSelBetter", str(int(((cs.p_holm < 0.05) & (cs.macro_f1_difference > 0)).sum())))
        macro(d, "TransferN", str(len(cs)))
        ext = g[g.target_kind == "external"]
        macro(d, "ExternalFoneMin", ext.target_macro_f1.min()); macro(d, "ExternalFoneMax", ext.target_macro_f1.max())
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines)


# ---------------------------------------------------------------- 4.6 robustness + background
def table_robust_shortcut() -> str:
    rb = read_csv(R8 / "robustness" / "robustness_summary.csv")
    bg = read_csv(R8 / "background_shortcut" / "background_shortcut_results.csv")
    lines = ["\\begin{tabular}{l l r r r r r r}", "\\toprule",
             " & & \\multicolumn{3}{c}{\\textbf{Corruptions}} & \\multicolumn{3}{c}{\\textbf{Background test (accuracy)}} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
             "\\textbf{Dataset} & \\textbf{Model} & \\textbf{Clean F1} & \\textbf{Corrupted F1} & \\textbf{mCE} & "
             "\\textbf{Original} & \\textbf{Leaf only} & \\textbf{Background only} \\\\", "\\midrule"]
    for d in DS:
        a = rb[rb.dataset == d] if rb is not None else pd.DataFrame()
        b = bg[bg.dataset == d] if bg is not None else pd.DataFrame()
        if a.empty:
            lines.append(f"{DS[d][1]} & \\multicolumn{{7}}{{c}}{{{PENDING}}} \\\\"); lines.append("\\midrule")
            continue
        a = a.assign(m=a.model_id.map(lambda x: "Selected" if not x.startswith("baseline__") else short(x)))
        for i, r in enumerate(a.sort_values("mce").itertuples()):
            br = b[b.model_id == r.model_id]
            if len(br):
                br = br.iloc[0]
                star = "$^{*}$" if br.background_only_p_above_chance < 0.05 else ""
                bcells = f"{br.accuracy_original:.3f} & {br.accuracy_leaf_only:.3f} & {br.accuracy_background_only:.3f}{star}"
            else:
                bcells = f"{PENDING} & & "
            lines.append(f"{DS[d][1] if i == 0 else ''} & {r.m} & {r.clean_macro_f1:.3f} & {r.mean_corrupted_macro_f1:.3f} & {r.mce:.2f} & {bcells} \\\\")
        lines.append("\\midrule")
        sel = a[~a.model_id.str.startswith("baseline__")].iloc[0]
        macro(d, "CorruptMin", a.mean_corrupted_macro_f1.min()); macro(d, "CorruptMax", a.mean_corrupted_macro_f1.max())
        macro(d, "RelRobMin", a.relative_robustness.min()); macro(d, "RelRobMax", a.relative_robustness.max())
        macro(d, "SelMce", f(sel.mce, 2)); macro(d, "SelMceRank", str(int((a.mce < sel.mce).sum()) + 1))
        if not b.empty:
            macro(d, "BgChance", b.chance_level.iloc[0]); macro(d, "BgN", str(int(b.n_images.iloc[0])))
            macro(d, "BgSigModels", str(int((b.background_only_p_above_chance < 0.05).sum())))
            drop = (b.accuracy_original - b.accuracy_leaf_only) * 100
            macro(d, "LeafDropMin", f(drop.min(), 1)); macro(d, "LeafDropMax", f(drop.max(), 1))
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines)


# ---------------------------------------------------------------- 4.7 XAI + lesion localization
def table_xai() -> str:
    lesion = read_csv(R8 / "lesion_localization" / "lesion_localization_summary.csv")
    lines = ["\\begin{tabular}{l l c c c c c}", "\\toprule",
             " & & \\multicolumn{2}{c}{\\textbf{Deletion AUC} $\\downarrow$} & \\multicolumn{2}{c}{\\textbf{Insertion AUC} $\\uparrow$} & \\textbf{Lesion} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
             "\\textbf{Dataset} & \\textbf{Model} & Grad-CAM++ & Random & Grad-CAM++ & Random & \\textbf{pointing} \\\\", "\\midrule"]
    for d in DS:
        files = sorted((R8 / "xai" / d).glob("*/*/xai_vs_random.json"))
        if not files:
            lines.append(f"{DS[d][1]} & \\multicolumn{{6}}{{c}}{{{PENDING}}} \\\\"); lines.append("\\midrule")
            continue
        rows, faithful = [], 0
        for p in files:
            x = json.loads(p.read_text()); mid = p.parent.name
            ok = x["deletion_auc"]["wilcoxon_one_sided_p"] < 0.05 and x["insertion_auc"]["wilcoxon_one_sided_p"] < 0.05
            faithful += ok
            lr = lesion[(lesion.source == d) & (lesion.model_id == mid)] if lesion is not None else pd.DataFrame()
            rows.append(("Selected" if not mid.startswith("baseline__") else short(mid), x, lr.iloc[0] if len(lr) else None))
        for i, (m, x, lr) in enumerate(sorted(rows, key=lambda t: (t[0] == "Selected", t[0]))):
            pt = f"{lr.pointing_game:.2f}" if lr is not None else PENDING
            lines.append(f"{DS[d][1] if i == 0 else ''} & {m} & {x['deletion_auc']['median_gradcam']:.3f} & {x['deletion_auc']['median_random']:.3f} & "
                         f"{x['insertion_auc']['median_gradcam']:.3f} & {x['insertion_auc']['median_random']:.3f} & {pt} \\\\")
        lines.append("\\midrule")
        macro(d, "XaiFaithful", str(faithful)); macro(d, "XaiN", str(len(files)))
        macro(d, "XaiImages", str(json.loads(files[0].read_text())["n_images"]))
        if lesion is not None and (lesion.source == d).any():
            l = lesion[lesion.source == d]
            macro(d, "LesionPointMin", f(l.pointing_game.min(), 2)); macro(d, "LesionPointMax", f(l.pointing_game.max(), 2))
            macro(d, "LesionChance", f(l.pointing_chance.iloc[0], 3)); macro(d, "LesionN", str(int(l.n_images.iloc[0])))
            macro(d, "LesionFocusMin", f(l.median_focus_ratio.min(), 1)); macro(d, "LesionFocusMax", f(l.median_focus_ratio.max(), 1))
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines)


# ---------------------------------------------------------------- 4.8 edge
def table_edge(final: dict) -> str:
    # Both phones (reviewer, 19 Nov 2026: make the two-device claim checkable in this table too).
    lines = ["\\begin{tabular}{l l r c r r r r r r r r r}", "\\toprule",
             " & & & & & \\multicolumn{4}{c}{\\textbf{Redmi Note 14, p50 (ms)}} & "
             "\\multicolumn{4}{c}{\\textbf{Galaxy A54, p50 (ms)}} \\\\", "\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
             "\\textbf{Dataset} & \\textbf{Variant} & \\textbf{Size (MB)} & \\textbf{Parity} & \\textbf{Test F1} & "
             "1 thr. & 2 thr. & 4 thr. & \\textbf{Peak (MB)} & 1 thr. & 2 thr. & 4 thr. & \\textbf{Peak (MB)} \\\\",
             "\\midrule"]
    for d in DS:
        fin = final.get(d)
        if not fin:
            lines.append(f"{DS[d][1]} & \\multicolumn{{12}}{{c}}{{{PENDING}}} \\\\"); lines.append("\\midrule")
            continue
        sel = fin["sel"]; run = ROOT / "runs" / "export" / sel["selected_model_id"] / f"seed_{sel['selected_seed']}"
        par = json.loads((run / "conversion_parity.json").read_text()) if (run / "conversion_parity.json").exists() else None
        if par is None:
            lines.append(f"{DS[d][1]} & \\multicolumn{{12}}{{c}}{{{PENDING}}} \\\\"); lines.append("\\midrule")
            continue
        audit = json.loads((run / "quantization_audit.json").read_text())
        for i, v in enumerate(["int8", "fp16", "fp32"]):
            if v not in par["pytorch_vs_tflite"]:
                continue
            pr = par["pytorch_vs_tflite"][v]
            agree = f"{pr['prediction_agreement']:.2f}" + (" \\checkmark" if pr["parity_passed"] else "")
            te = run / f"test_eval_{v}.json"
            tf1 = f"{json.loads(te.read_text())['metrics']['macro_f1']:.3f}" if te.exists() else PENDING
            # Phone latency: the one-session pinned benchmark of all models (median of two interleaved
            # rounds) when available; otherwise the per-model run under runs/export/android/.
            sid = f"{DS[d][0].lower()}_tau8_{sel['selected_model_id']}_s{sel['selected_seed']}_{v}"
            sess = SESSION.loc[sid] if SESSION is not None and sid in SESSION.index else None
            bench = ROOT / "runs" / "export" / "android"
            bj = [] if sess is not None else sorted(bench.glob(f"*{sel['selected_model_id']}_s{sel['selected_seed']}_{v}/android_benchmark.json"))
            if sess is not None:
                b = {t: {"inference_p50_ms": float(sess[f"p50_{t}t"])} for t in (1, 2, 4)}
                bj = [sid]
                lat = " & ".join(f"{b[t]['inference_p50_ms']:.2f}" for t in (1, 2, 4))
                peak = f"{sess['peak_mb']:.0f}"
            elif bj:
                b = {x["threads"]: x for x in json.loads(bj[-1].read_text())["benchmarks"]}
                lat = " & ".join(f"{b[t]['inference_p50_ms']:.2f}" if t in b else PENDING for t in (1, 2, 4))
                peak = b[1]["repetition_results"][0].get("peak_memory_overall_mb")
                peak = f"{peak:.0f}" if peak else PENDING
            else:
                lat, peak = f"{PENDING} & & ", ""
            if v == "int8":
                macro(d, "IntAgree", f(pr["prediction_agreement"], 3)); macro(d, "IntParityN", str(par.get("n_images", PENDING)))
                macro(d, "IntPassed", "passed" if pr["parity_passed"] else "failed")
                if bj and 2 in b:
                    macro(d, "IntPhoneTwo", f(b[2]["inference_p50_ms"], 2))
            name = v.upper() + (" (deployed)" if v == par["deployed_variant"] else "")
            size = audit["variants"][v]["model_size_kb"] / 1024
            if SESSION_GAL is not None and sid in SESSION_GAL.index:
                g = SESSION_GAL.loc[sid]
                gal = " & ".join(f"{float(g[f'p50_{t}t']):.2f}" for t in (1, 2, 4)) + f" & {float(g['peak_mb']):.0f}"
                if v == par["deployed_variant"]:
                    macro(d, "GalDeployedTwo", f(float(g["p50_2t"]), 2)); macro(d, "GalDeployedFour", f(float(g["p50_4t"]), 2))
                    macro(d, "GalDeployedFourGainPct", f"{100 * (1 - float(g['p50_4t']) / float(g['p50_2t'])):.0f}")
            else:
                gal = f"{PENDING} & & & "
            lines.append(f"{DS[d][1] if i == 0 else ''} & {name} & {size:.2f} & {agree} & {tf1} & {lat} & {peak} & {gal} \\\\")
            if v == par["deployed_variant"]:
                macro(d, "DeployedVariant", v.upper()); macro(d, "DeployedSizeMB", f(size, 2))
                if te.exists():
                    macro(d, "DeployedTestFone", json.loads(te.read_text())["metrics"]["macro_f1"])
                if bj:
                    macro(d, "PhoneOne", f(b[1]["inference_p50_ms"], 2)); macro(d, "PhoneTwo", f(b[2]["inference_p50_ms"], 2))
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines)


# ---------------------------------------------------------------- extra in-text numbers
def extras(final: dict, initial: dict) -> None:
    from scipy.stats import binomtest
    R0 = ROOT / "audits" / "tau0"
    for d, fin in final.items():
        t = fin["test"]
        macro(d, "FinalFoneMin", t.raw_macro_f1.min()); macro(d, "FinalFoneMax", t.raw_macro_f1.max())
        ini = initial.get(d)
        if ini:
            if ini["fidelity"]:
                macro(d, "InitProxyRho", ini["fidelity"]["spearman_rho"])
            if ini["search"]:
                macro(d, "InitHvP", f(ini["search"]["search_algorithm_comparison"]["wilcoxon_one_sided_p"], 2))
        pc = read_csv(ROOT / "runs" / d / "statistics" / "per_class_metrics.csv")
        if pc is not None:
            med = pc.groupby("class").agg(f1=("f1", "median"), n=("support", "first")).sort_values("f1")
            macro(d, "WorstClass", med.index[0]); macro(d, "WorstClassFone", med.f1.iloc[0]); macro(d, "WorstClassSupport", str(int(med.n.iloc[0])))
        # transfer: change from the initial to the final manifests (same locked-model roles, same targets)
        r8, r0 = read_csv(R8 / "external" / "transfer_results.csv"), read_csv(R0 / "external" / "transfer_results.csv")
        if r8 is not None and r0 is not None and (r8.source == d).any():
            a = r8[r8.source == d].assign(k=lambda x: x.model_id.where(x.model_id.str.startswith("baseline__"), "SELECTED"))
            b = r0[r0.source == d].assign(k=lambda x: x.model_id.where(x.model_id.str.startswith("baseline__"), "SELECTED"))
            j = a.merge(b, on=["k", "target"], suffixes=("", "_0"))
            macro(d, "TransferInDomainChange", float((j.in_domain_macro_f1_same_classes - j.in_domain_macro_f1_same_classes_0).median()))
            macro(d, "TransferTargetChange", float((j.target_macro_f1 - j.target_macro_f1_0).median()))
        conf = read_csv(R8 / "external" / "errors" / "transfer_confusions.csv")
        if conf is not None and (conf.source == d).any():
            c = conf[(conf.source == d) & (conf.scope == "all_models")].sort_values("share_of_true_class", ascending=False).iloc[0]
            macro(d, "TopConfTrue", c["true"]); macro(d, "TopConfPred", c["predicted"]); macro(d, "TopConfShare", f(100 * c.share_of_true_class, 0))
            macro(d, "TopConfTarget", {"tealeafdiseasebd": "TeaLeafDiseaseBD", "tea_sickness_kenya": "the Kenyan dataset"}.get(c.target, DS.get(c.target, (0, c.target))[1]))
        pcond = read_csv(R8 / "robustness" / "robustness_summary.csv")
        if pcond is not None and (pcond.dataset == d).any():
            macro(d, "WorstCorruption", pcond[pcond.dataset == d].worst_corruption.mode().iloc[0].replace("_", " ").replace("gaussian", "Gaussian").capitalize()
                  if not pcond[pcond.dataset == d].worst_corruption.mode().iloc[0].startswith("gaussian")
                  else pcond[pcond.dataset == d].worst_corruption.mode().iloc[0].replace("_", " ").replace("gaussian", "Gaussian"))
        bg = read_csv(R8 / "background_shortcut" / "background_shortcut_results.csv")
        if bg is not None and (bg.dataset == d).any():
            b = bg[(bg.dataset == d) & (bg.background_only_p_above_chance < 0.05)]
            macro(d, "BgSigNames", ", ".join(short(m) if m.startswith("baseline__") else "the selected model" for m in b.model_id) or "none")
            if len(b):
                macro(d, "BgSigAcc", b.accuracy_background_only.max())
        qc = read_csv(R8 / "xai_masks" / d / "qc_review" / "mask_qc_sample.csv")
        if qc is not None and qc.verdict.notna().all() and len(qc):
            k, n = int(qc.verdict.isin(["good", "minor"]).sum()), len(qc)
            ci = binomtest(k, n).proportion_ci(method="exact")
            macro(d, "MaskAcceptable", f(100 * k / n, 0)); macro(d, "MaskAcceptLo", f(100 * ci.low, 0)); macro(d, "MaskAcceptHi", f(100 * ci.high, 0))
            macro(d, "MaskN", str(n)); macro(d, "MaskBad", str(int((qc.verdict == "bad").sum())))
            macro(d, "MaskAcceptN", str(k))
            pi = read_csv(R8 / "background_shortcut" / "background_shortcut_per_image.csv")
            if pi is not None:
                j = pi[pi.dataset == d].merge(qc[qc.verdict.isin(["good", "minor"])][["sample_id"]], on="sample_id")
                drop = j.groupby("model_id").apply(lambda g: 100 * ((g.pred_original == g.y_true).mean() - (g.pred_leaf_only == g.y_true).mean()))
                macro(d, "MaskLeafDropMin", f(drop.min(), 1)); macro(d, "MaskLeafDropMax", f(drop.max(), 1))
        # calibration (temperature scaling on validation logits)
        t = fin["test"]
        cal = read_csv(R8 / "secondary" / "calibration_identifiability.csv")
        macro(d, "TempMin", f(t.temperature.min(), 2)); macro(d, "TempMax", f(t.temperature.max(), 2))
        macro(d, "EceRawMin", t.raw_ece.min()); macro(d, "EceRawMax", t.raw_ece.max())
        macro(d, "EceCalMin", t.calibrated_ece.min()); macro(d, "EceCalMax", t.calibrated_ece.max())
        macro(d, "NEceImproved", str(int((t.calibrated_ece < t.raw_ece).sum())))
        if cal is not None and (cal.dataset == d).any():
            c = cal[cal.dataset == d]
            macro(d, "NCalibIdentifiable", str(int(c.calibration_identifiable.astype(str).str.lower().eq("true").sum())))
            macro(d, "ValErrMin", str(int(c.validation_errors.min()))); macro(d, "ValErrMax", str(int(c.validation_errors.max())))
        # per-image XAI details: confidence drop, leaf focus (predicted-class maps)
        rows = []
        for p in sorted((R8 / "xai" / d).glob("*/*/xai_details.json")):
            x = pd.DataFrame(json.loads(p.read_text())); x = x[x.target_type == "predicted"]
            rows.append({"conf": x.confidence_drop_top20.median(), "focus": x.mask_focus_ratio.median(),
                         "point": x.mask_pointing_game.mean(), "energy": x.mask_energy_inside_mask.median()})
        if rows:
            xr = pd.DataFrame(rows)
            macro(d, "ConfDropMin", f(xr.conf.min(), 2)); macro(d, "ConfDropMax", f(xr.conf.max(), 2))
            macro(d, "LeafFocusMin", f(xr.focus.min(), 1)); macro(d, "LeafFocusMax", f(xr.focus.max(), 1))
            macro(d, "LeafPointMin", f(100 * xr.point.min(), 0)); macro(d, "LeafPointMax", f(100 * xr.point.max(), 0))
            macro(d, "LeafEnergyMin", f(xr.energy.min(), 2)); macro(d, "LeafEnergyMax", f(xr.energy.max(), 2))
    box = read_csv(R8 / "lesion_localization" / "box_qc_verdicts.csv")
    if box is not None:
        for d in final:
            macro(d, "BoxProblems", str(int((box.verdict != "ok").sum()))); macro(d, "BoxN", str(len(box)))


# ---------------------------------------------------------------- 4.7 sanity checks (Adebayo et al., 2018)
def table_sanity() -> str:
    """Cascading parameter randomization: median similarity of the randomized to the trained map."""
    lines = ["\\begin{tabular}{l l c c c c c c c}", "\\toprule",
             " & & \\multicolumn{4}{c}{\\textbf{Spearman}, cascading to depth} & \\multicolumn{2}{c}{\\textbf{All layers}} & \\textbf{Indep.} \\\\",
             "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}",
             "\\textbf{Dataset} & \\textbf{Model} & top & 25\\% & 50\\% & 100\\% & SSIM & HOG & Spearman \\\\", "\\midrule"]
    for d in DS:
        mr = read_csv(R8 / "sanity" / d / "model_randomization.csv")
        if mr is None:
            lines.append(f"{DS[d][1]} & \\multicolumn{{8}}{{c}}{{{PENDING}}} \\\\"); lines.append("\\midrule")
            continue
        per, rows = {}, []
        for m, g in mr.groupby("model"):
            c, ind = g[g["mode"] == "cascading"], g[g["mode"] == "independent"]
            ns = sorted(c.n_randomized.unique()); total = c.n_randomized.max()
            at = lambda fr: c[c.n_randomized == min(ns, key=lambda n: abs(n - fr * total))]
            top = c[c.n_randomized == ns[0]]
            per[m] = {"top": top.spearman.median(), "q": at(0.25).spearman.median(), "half": at(0.5).spearman.median(),
                      "full": at(1.0).spearman.median(), "ssim": at(1.0).ssim.median(), "hog": at(1.0).hog.median(),
                      "ssim_half": at(0.5).ssim.median(), "hog_half": at(0.5).hog.median(),
                      "indep": ind[ind.n_randomized > ns[0]].spearman.median()}
            rows.append(("Selected" if m == "selected" else NAMES.get(m, m), per[m]))
        for i, (m, v) in enumerate(sorted(rows, key=lambda t: (t[0] == "Selected", t[0]))):
            lines.append(f"{DS[d][1] if i == 0 else ''} & {m} & " + " & ".join(f(v[k], 2) for k in ("top", "q", "half", "full", "ssim", "hog", "indep")) + " \\\\")
        lines.append("\\midrule")
        t = pd.DataFrame(per).T
        for key, col in (("SanTop", "top"), ("SanHalf", "half"), ("SanFull", "full"), ("SanFullSsim", "ssim"), ("SanFullHog", "hog"),
                         ("SanHalfSsim", "ssim_half"), ("SanHalfHog", "hog_half"), ("SanIndep", "indep")):
            macro(d, key + "Min", f(t[col].min(), 2)); macro(d, key + "Max", f(t[col].max(), 2))
        macro(d, "SanN", str(int(mr.groupby("model").sample_id.nunique().iloc[0])))
        macro(d, "SanFullBelowHalf", str(int((t.full < 0.5).sum()))); macro(d, "SanModels", str(len(t)))
        # data randomization: random-label model from ImageNet weights (SanData...) or from scratch (SanDataScr...)
        for suffix, init in (("", ""), ("_scratch", "Scr")):
            dr = read_csv(R8 / "sanity" / d / f"data_randomization{suffix}.csv")
            tr = R8 / "sanity" / d / f"data_randomization_training{suffix}.json"
            if dr is None or not tr.exists():
                continue
            info = json.loads(tr.read_text())
            for m, tag in (("selected", "Sel"), ("resnet18", "Res")):
                g = dr[dr.model == m]
                if g.empty or m not in info:
                    continue
                k = f"SanData{init}{tag}"
                macro(d, f"{k}Sp", f(g.spearman.median(), 2)); macro(d, f"{k}Ssim", f(g.ssim.median(), 2))
                macro(d, f"{k}Hog", f(g.hog.median(), 2)); macro(d, f"{k}Epochs", str(info[m]["epochs"]))
                macro(d, f"{k}Acc", f(100 * info[m]["final_train_accuracy"], 1))
                macro(d, f"{k}Reached", "yes" if info[m]["reached_target"] else "no")
        # lesion-localization control: trained vs random-label model, same TeaLeafDiseaseBD images
        lc = read_csv(R8 / "sanity" / d / "lesion_control_summary.csv")
        if lc is not None:
            for r in lc.itertuples():
                k = f"SanLes{'Scr' if r.init == 'scratch' else ''}{'Sel' if r.model == 'selected' else 'Res'}"
                macro(d, f"{k}Trained", f(r.pointing_trained, 2)); macro(d, f"{k}Random", f(r.pointing_random_label, 2))
                macro(d, f"{k}P", pcmp(r.mcnemar_one_sided_p))
                macro(d, f"{k}FocusTrained", f(r.median_focus_trained, 1)); macro(d, f"{k}FocusRandom", f(r.median_focus_random_label, 1))
                macro(d, f"{k}FocusP", pcmp(r.wilcoxon_focus_one_sided_p))
                macro(d, "SanLesN", str(int(r.n_images)))
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines)

# ---------------------------------------------------------------- 4.8 latency of all models, robust selection
CPU_CSV = ROOT / "audits" / "latency" / "latency_results.csv"  # tools/latency_benchmark.py (ONNX Runtime, 1 thread)


def name_list(names) -> str:
    """'A', 'A and B', 'A, B and C'; 'none' when empty (for running text)."""
    names = list(names)
    return "none" if not names else names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _arch(model_id: str) -> tuple[str, int]:
    """'baseline__resnet18_r224_d0.2' or 'shufflenet_v2_x1_0_r160_d0.3' -> ('resnet18', 224)."""
    import re
    m = re.match(r"(?:baseline__)?(.+)_r(\d+)_d[\d.]+$", model_id)
    return m.group(1), int(m.group(2))


def table_latency(final: dict) -> str:
    """Deployed LiteRT variant of every locked model and its pinned on-device latency on two phones (one session
    each, same model files), with the single-thread desktop CPU latency (ONNX Runtime FP32) of the same architecture."""
    from scipy.stats import spearmanr
    cpu = pd.read_csv(CPU_CSV).set_index(["backbone", "resolution"]) if CPU_CSV.exists() else None
    lines = ["\\begin{tabular}{l l r l c r r r r r r}", "\\toprule",
             " & & & & & & \\multicolumn{2}{c}{\\textbf{Redmi Note 14 (ms)}} & \\multicolumn{2}{c}{\\textbf{Galaxy A54 (ms)}} & "
             "\\textbf{CPU (ms)} \\\\",
             "\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-11}",
             "\\textbf{Dataset} & \\textbf{Model} & \\textbf{Test F1} & \\textbf{Deployed} & \\textbf{INT8 agree.} & "
             "\\textbf{Size (MB)} & 1 thread & 2 threads & 1 thread & 2 threads & 1 thread \\\\", "\\midrule"]
    deployed = []  # (phone 2-thread latency, CPU latency, MFLOPs, params) of every deployed model, for the correlations
    two_phones = []  # (Redmi, Galaxy) 2-thread latency of every deployed model
    for d in DS:
        fin = final.get(d)
        if not fin or SESSION is None:
            lines.append(f"{DS[d][1]} & \\multicolumn{{10}}{{c}}{{{PENDING}}} \\\\"); lines.append("\\midrule")
            continue
        sel, test = fin["sel"], fin["test"].set_index("model_id")
        short = DS[d][0].lower()
        items = [(sel["selected_model_id"], ROOT / "runs" / "export" / sel["selected_model_id"] / f"seed_{sel['selected_seed']}",
                  f"{short}_tau8_{sel['selected_model_id']}_s{sel['selected_seed']}", True)]
        for par in sorted((ROOT / "runs" / "export" / "baselines" / d).glob("*/seed_*/conversion_parity.json")):
            m, sd = par.parent.parent.name, par.parent.name
            items.append((m, par.parent, f"bl_{short}_tau8_{m}_{sd.replace('seed_', 's')}", False))
        recs = []
        for m, run, sid, is_sel in items:
            if not (run / "conversion_parity.json").exists():  # not exported yet -> row pending
                continue
            par = json.loads((run / "conversion_parity.json").read_text()); v = par["deployed_variant"]
            size = json.loads((run / "quantization_audit.json").read_text())["variants"][v]["model_size_kb"] / 1024
            key = f"{sid}_{v}"
            if key not in SESSION.index or m not in test.index:
                continue
            gal = SESSION_GAL is not None and key in SESSION_GAL.index
            recs.append({"m": m, "sel": is_sel, "f1": test.loc[m, "raw_macro_f1"], "v": v.upper(), "size": size,
                         "agree": par["pytorch_vs_tflite"]["int8"]["prediction_agreement"],
                         "t1": SESSION.loc[key, "p50_1t"], "t2": SESSION.loc[key, "p50_2t"],
                         "g1": SESSION_GAL.loc[key, "p50_1t"] if gal else None,
                         "g2": SESSION_GAL.loc[key, "p50_2t"] if gal else None})
        if len(recs) < len(items):
            lines.append(f"{DS[d][1]} & \\multicolumn{{10}}{{c}}{{{PENDING}}} \\\\"); lines.append("\\midrule")
            continue
        recs.sort(key=lambda r: r["t2"])
        for i, r in enumerate(recs):
            name = "Selected$^{a}$" if r["sel"] else NAMES[r["m"].replace("baseline__", "").split("_r")[0]]
            c = cpu.loc[_arch(r["m"])] if cpu is not None else None
            gal = " & ".join(f"{r[k]:.2f}" if r[k] is not None else PENDING for k in ("g1", "g2"))
            lines.append(f"{DS[d][1] if i == 0 else ''} & {name} & {r['f1']:.3f} & {r['v']} & {r['agree']:.2f} & "
                         f"{r['size']:.2f} & {r['t1']:.2f} & {r['t2']:.2f} & {gal} & "
                         f"{(f'{c.onnx_median_ms:.2f}' if c is not None else PENDING)} \\\\")
            if r["g2"] is not None:
                two_phones.append((r["t2"], r["g2"]))
            if c is not None:
                deployed.append((r["t2"], c.onnx_median_ms, c.flops_m, c.params_m))
            if r["sel"] and c is not None:
                macro(d, "CpuSel", f(c.onnx_median_ms, 2))
        lines.append("\\midrule")
        s_ = next(r for r in recs if r["sel"]); base = [r for r in recs if not r["sel"]]
        macro(d, "SelLatRank", str(1 + sum(r["t2"] < s_["t2"] for r in base)))
        faster = [r for r in base if r["t2"] < s_["t2"]]
        macro(d, "NFasterBase", str(len(faster)))
        macro(d, "FasterBaseNames", name_list(NAMES[r["m"].replace("baseline__", "").split("_r")[0]] for r in faster))
        macro(d, "BaseLatMin", f(min(r["t2"] for r in base), 2)); macro(d, "BaseLatMax", f(max(r["t2"] for r in base), 2))
        macro(d, "NIntFail", str(sum(r["agree"] < 1.0 and r["v"] != "INT8" for r in recs)))
        macro(d, "NModelsLat", str(len(recs)))
        if all(r["g2"] is not None for r in recs):  # the same summaries on the second phone
            faster = [r for r in base if r["g2"] < s_["g2"]]
            macro(d, "PhoneTwoGal", f(s_["g2"], 2)); macro(d, "PhoneOneGal", f(s_["g1"], 2))
            macro(d, "SelLatRankGal", str(1 + len(faster))); macro(d, "NFasterBaseGal", str(len(faster)))
            macro(d, "FasterBaseNamesGal", name_list(NAMES[r["m"].replace("baseline__", "").split("_r")[0]] for r in faster))
            macro(d, "BaseLatMinGal", f(min(r["g2"] for r in base), 2)); macro(d, "BaseLatMaxGal", f(max(r["g2"] for r in base), 2))
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    if cpu is not None:  # desktop CPU: one row per distinct architecture
        ctx = json.loads((CPU_CSV.parent / "latency_context.json").read_text())
        c = cpu.reset_index()
        fastest = c.loc[c.onnx_median_ms.idxmin()]
        macros["resCpuName"] = ctx["cpu"].replace("(R)", "").replace("(TM)", "").replace("  ", " ")
        macros["resCpuNArch"] = str(len(c))
        macros["resCpuMin"] = f(c.onnx_median_ms.min(), 2); macros["resCpuMax"] = f(c.onnx_median_ms.max(), 2)
        macros["resCpuFastest"] = NAMES.get(fastest.backbone, fastest.backbone)
        macros["resCpuRhoFlops"] = f(spearmanr(c.onnx_median_ms, c.flops_m)[0], 2)
        macros["resCpuRhoParams"] = f(spearmanr(c.onnx_median_ms, c.params_m)[0], 2)
        macros["resCpuRhoParamsP"] = pcmp(spearmanr(c.onnx_median_ms, c.params_m)[1])
    if len(deployed) >= 10:  # phone (deployed variants, all datasets) against the cost proxies
        ph = np.array(deployed)
        macros["resPhoneNDeployed"] = str(len(ph))
        macros["resPhoneRhoCpu"] = f(spearmanr(ph[:, 0], ph[:, 1])[0], 2)
        macros["resPhoneRhoFlops"] = f(spearmanr(ph[:, 0], ph[:, 2])[0], 2)
        macros["resPhoneRhoParams"] = f(spearmanr(ph[:, 0], ph[:, 3])[0], 2)
    if len(two_phones) >= 10:  # second phone against the first, same deployed model files
        tp = np.array(two_phones)
        ratio = tp[:, 1] / tp[:, 0]
        macros["resPhoneGalNDeployed"] = str(len(tp))
        macros["resPhoneGalRho"] = f(spearmanr(tp[:, 0], tp[:, 1])[0], 2)
        macros["resPhoneGalFasterPctMed"] = f"{100 * (1 - np.median(ratio)):.0f}"
        macros["resPhoneGalFasterPctMin"] = f"{100 * (1 - ratio.max()):.0f}"
        macros["resPhoneGalFasterPctMax"] = f"{100 * (1 - ratio.min()):.0f}"
    agreement = session_round_agreement(_SESSION_GAL_DIR)
    if agreement:
        macros["resPhoneGalRoundMed"] = f(agreement[0], 1); macros["resPhoneGalRoundMax"] = f(agreement[1], 1)
    return "\n".join(lines)


# ---------------------------------------------------------------- 4.5 published results on the same datasets
LITERATURE_CSV = ROOT / "literature" / "published_results_same_datasets.csv"


def table_literature(final: dict, initial: dict) -> str:
    """Published accuracy / macro-F1 on the three study datasets (literature/published_results_same_datasets.csv,
    values as reported, with where each was checked) next to this study's selected model on the initial and the
    final manifests (accuracy and macro-F1 in %, 95% bootstrap interval for macro-F1)."""
    lit = pd.read_csv(LITERATURE_CSV, dtype=str, keep_default_na=False)
    # Fixed widths (\scriptsize, ~16.5 cm text width) so long cells wrap instead of shrinking the table.
    lines = ["\\begin{tabular}{l L{2.2cm} L{2.6cm} r L{3.5cm} L{1.7cm} r L{1.7cm}}", "\\toprule",
             "\\textbf{Data} & \\textbf{Study} & \\textbf{Model} & \\textbf{Par.\\,(M)} & \\textbf{Evaluation protocol} & "
             "\\textbf{Duplicate control} & \\textbf{Acc.\\,(\\%)} & \\textbf{Macro-F1 (\\%)} \\\\", "\\midrule"]
    for d in DS:
        rows = []
        for r in lit[lit.dataset == d].itertuples():
            col, _, letter = r.note.partition(":")  # note = "<column>:<footnote letter>", e.g. "accuracy:a"

            def val(name, value):
                return (value + (f"$^{{{letter}}}$" if col == name else "")) if value else "--"
            rows.append([f"{r.study}~\\cite{{{r.cite_key}}}", r.model, f"{float(r.params_m):.2f}" if r.params_m else "--",
                         r.protocol, r.leakage_control, val("accuracy", r.accuracy), val("macro_f1", r.macro_f1)])
        for label, run, kind in (("This study, initial manifests", initial.get(d), "initial"),
                                 ("This study, final manifests", final.get(d), "final")):
            if not run:
                rows.append([label, PENDING, "", "", "", PENDING, PENDING])
                continue
            s = row_of(run["test"], "selected")
            summ = run["sel"]["selected_model_summary"]
            if kind == "initial":
                protocol = "Grouped 70/15/15 split; identical difference hashes grouped"
                if d == "tea_leaf_disease":
                    m0 = pd.read_csv(ROOT / "data" / "manifests_tau0" / f"{d}.csv", usecols=["sample_id", "split"])
                    m8 = pd.read_csv(ROOT / "data" / "manifests" / f"{d}.csv", usecols=["sample_id", "split"])
                    j = m0.merge(m8, on="sample_id", suffixes=("", "_8"))
                    test0 = j[j.split == "test"]
                    protocol += (f"; augmented copies treated as raw ({(test0.split_8 == 'excluded').sum():,} of "
                                 f"{len(test0):,} test images)").replace(",", "{,}")
                control = "$\\tau = 0$"
            else:
                protocol = "Grouped 70/15/15 split; near-duplicate photographs grouped; raw test images only"
                if d == "tea_leaf_disease":
                    protocol += "; augmented copies excluded"
                control = "$\\tau = 8$, visually verified"
            arch = selected_label(run["sel"]["selected_model_id"]).split(" (")[0]  # full config in the 4.2/4.4 text
            rows.append([label, arch, f"{summ['params_m']:.2f}",
                         protocol, control, f"{100 * s.raw_accuracy:.1f}",
                         f"{100 * s.raw_macro_f1:.1f} ({100 * s.raw_macro_f1_ci_low:.1f}--{100 * s.raw_macro_f1_ci_high:.1f})"])
        for i, r in enumerate(rows):
            lines.append(f"{DS[d][0] if i == 0 else ''} & " + " & ".join(r) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    # In-text numbers: published TLD values on the augmented-copy split vs our initial and final values.
    tld = lit[(lit.dataset == "tea_leaf_disease") & (lit.macro_f1 != "")]
    if len(tld):
        macros["resLitTLDFoneMax"] = f"{tld.macro_f1.astype(float).max():.2f}"
    for d in DS:
        if initial.get(d):
            macro(d, "InitSelFonePct", f(100 * row_of(initial[d]["test"], "selected").raw_macro_f1, 1))
        if final.get(d):
            macro(d, "SelFonePct", f(100 * row_of(final[d]["test"], "selected").raw_macro_f1, 1))
        pub = lit[(lit.dataset == d) & (lit.accuracy != "") & (lit.note != "accuracy:a")].accuracy.astype(float)  # a = validation only
        if len(pub):
            macro(d, "LitAccMin", f(pub.min(), 1)); macro(d, "LitAccMax", f(pub.max(), 1))
    return "\n".join(lines)


def table_cpu_torch() -> str:
    """Supplement: single-thread CPU latency per locked architecture, ONNX Runtime (main text) and PyTorch eager."""
    if not CPU_CSV.exists():
        return PENDING
    c = pd.read_csv(CPU_CSV).sort_values("onnx_median_ms")
    lines = ["\\begin{tabular}{l r r r r r}", "\\toprule",
             "\\textbf{Architecture} & \\textbf{Input (px)} & \\textbf{Params (M)} & \\textbf{MFLOPs} & "
             "\\textbf{ONNX Runtime} & \\textbf{PyTorch} \\\\", "\\midrule"]
    for r in c.itertuples():
        name = NAMES.get(r.backbone, "ShuffleNetV2-1.0" if r.backbone == "shufflenet_v2_x1_0" else r.backbone)
        lines.append(f"{name} & {r.resolution} & {r.params_m:.2f} & {r.flops_m:.0f} & {r.onnx_median_ms:.2f} & {r.torch_median_ms:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_selected_summary() -> str:
    """Selected model per dataset (columns), built from the macros computed elsewhere, so the table and the text
    cannot disagree. Called after all other macros exist."""
    def m(d, key):
        return macros.get(f"res{DS[d][0]}{key}", PENDING)
    rows = [
        ("Configuration", lambda d: m(d, "SelModel")),
        ("Parameters (M) / MFLOPs", lambda d: f"{m(d, 'SelParams')} / {m(d, 'SelFlops')}"),
        ("Test images", lambda d: m(d, "NTest")),
        ("Test macro-F1 (95\\% CI)", lambda d: f"{m(d, 'SelFone')} ({m(d, 'SelFoneLo')}--{m(d, 'SelFoneHi')})"),
        ("Baselines, test macro-F1", lambda d: f"{m(d, 'BaseFoneMin')}--{m(d, 'BaseFoneMax')}"),
        ("Significant differences (of 7)", lambda d: m(d, "NSig")),
        ("Largest $|$difference$|$", lambda d: m(d, "AbsDiffMax")),
        ("Detectable difference, 80\\% power$^{a}$", lambda d: m(d, "MddMed")),
        ("Equivalent at $\\delta = 0.02$ / 0.03 (of 7), unadjusted$^{b}$", lambda d: f"{m(d, 'NEquivTwo')} / {m(d, 'NEquivThree')}"),
        ("Equivalent at $\\delta = 0.02$ / 0.03 (of 7), Bonferroni$^{b}$", lambda d: f"{m(d, 'NEquivBonfTwo')} / {m(d, 'NEquivBonfThree')}"),
        ("All 5 seeds, median (SD; range)", lambda d: f"{m(d, 'SelSeedMedian')} ({m(d, 'SelSeedSd')}; {m(d, 'SelSeedMin')}--{m(d, 'SelSeedMax')})"),
        ("Calibration identifiable (of 8)", lambda d: m(d, "NCalibIdentifiable")),
        ("Weakest class (median F1)", lambda d: f"{m(d, 'WorstClass')} ({m(d, 'WorstClassFone')})"),
    ]
    lines = ["\\begin{tabular}{l " + "L{3.4cm} " * len(DS) + "}", "\\toprule",
             " & " + " & ".join(f"\\textbf{{{DS[d][1]}}}" for d in DS) + " \\\\", "\\midrule"]
    for label, fn in rows:
        lines.append(f"{label} & " + " & ".join(fn(d) for d in DS) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_group_ci() -> str | None:
    """Supplement: test macro-F1 intervals of every model under four bootstrap schemes (image-level as reported
    before the group-aware re-analysis; image-level class-stratified; group class-stratified = primary; group
    unstratified = sensitivity). audits/tau8/group_aware/model_cis.csv."""
    mc = read_csv(GA8 / "model_cis.csv")
    if mc is None:
        return None
    width = lambda k: mc[f"macro_f1_ci95_high_{k}"] - mc[f"macro_f1_ci95_low_{k}"]  # noqa: E731
    mc["r_clust"] = width("group_strat") / width("iid_strat")
    mc["r_orig"] = width("group_strat") / (mc.macro_f1_ci95_high_original - mc.macro_f1_ci95_low_original)
    for d in DS:
        g = mc[mc.dataset == d]
        if g.empty:
            continue
        macros[f"resGaClustWiden{DS[d][0]}Max"] = f(max(0.0, 100 * (g.r_clust.max() - 1)), 1)
        macros[f"resGaOrigWiden{DS[d][0]}Max"] = f(max(0.0, 100 * (g.r_orig.max() - 1)), 0)
        macros[f"resGaOrigNarrow{DS[d][0]}Max"] = f(max(0.0, 100 * (1 - g.r_orig.min())), 0)
    ci = lambda r, k: f"{getattr(r, f'macro_f1_ci95_low_{k}'):.3f}--{getattr(r, f'macro_f1_ci95_high_{k}'):.3f}"  # noqa: E731
    lines = ["\\begin{tabular}{l l r c c c c}", "\\toprule",
             " & & & \\multicolumn{2}{c}{\\textbf{Image-level}} & \\multicolumn{2}{c}{\\textbf{Duplicate groups}} \\\\",
             "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
             "\\textbf{Dataset} & \\textbf{Model} & \\textbf{Macro-F1} & \\textbf{Previous$^{a}$} & \\textbf{Stratified} & "
             "\\textbf{Stratified$^{b}$} & \\textbf{Unstratified$^{c}$} \\\\", "\\midrule"]
    shown = list(NAMES.values())
    for d in DS:
        g = mc[mc.dataset == d].copy()
        if g.empty:
            continue
        g["order"] = [len(shown) if s else shown.index(short(m)) if short(m) in shown else 99
                      for m, s in zip(g.model_id, g.is_selected)]
        for i, r in enumerate(g.sort_values("order").itertuples()):
            name = "Selected model" if r.is_selected else short(r.model_id)
            lines.append(f"{DS[d][1] if i == 0 else ''} & {name} & {r.macro_f1:.3f} & {r.macro_f1_ci95_low_original:.3f}--"
                         f"{r.macro_f1_ci95_high_original:.3f} & {ci(r, 'iid_strat')} & {ci(r, 'group_strat')} & {ci(r, 'group')} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def table_seeds() -> str | None:
    """Supplement: per model, locked-checkpoint test macro-F1 with its group-aware 95% interval next to the test
    macro-F1 of all five training seeds (median, SD, range); audits/tau8/group_aware/seed_table.csv."""
    st = read_csv(GA8 / "seed_table.csv")
    if st is None:
        return None
    if st.locked_check_abs_diff.max() > 1e-9:
        raise ValueError("seed_table.csv: locked checkpoint differs from its seed in all_seed_test_metrics.csv")
    lines = ["\\begin{tabular}{l l r r r r}", "\\toprule",
             "\\textbf{Dataset} & \\textbf{Model} & \\textbf{Locked checkpoint (95\\% CI)} & "
             "\\textbf{Seed median} & \\textbf{SD} & \\textbf{Range} \\\\", "\\midrule"]
    for d in DS:
        g = st[st.dataset == d].copy()
        if g.empty:
            continue
        shown = list(NAMES.values())
        g["order"] = [len(shown) if s else shown.index(short(m)) if short(m) in shown else 99
                      for m, s in zip(g.model_id, g.is_selected)]
        for i, r in enumerate(g.sort_values("order").itertuples()):
            name = "Selected model" if r.is_selected else short(r.model_id)
            lines.append(f"{DS[d][1] if i == 0 else ''} & {name} & {r.macro_f1:.3f} ({r.macro_f1_ci95_low_group_strat:.3f}--"
                         f"{r.macro_f1_ci95_high_group_strat:.3f}) & {r.seed_median:.3f} & {r.seed_sd:.3f} & "
                         f"{r.seed_min:.3f}--{r.seed_max:.3f} \\\\")
        lines.append("\\midrule")
        sel = g[g.is_selected].iloc[0]
        macro(d, "SelLockedMinusSeedMedian", sel.macro_f1 - sel.seed_median)
        base = g[~g.is_selected]
        macro(d, "BaseSeedSdMin", base.seed_sd.min()); macro(d, "BaseSeedSdMax", base.seed_sd.max())
        macro(d, "SelSeedRankByMedian", str(int((g.seed_median > sel.seed_median).sum()) + 1))
    gaps = (st[st.is_selected].macro_f1 - st[st.is_selected].seed_median).abs()
    macros["resAllSelLockedSeedGapMax"] = f(gaps.max(), 3)
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def table_baseline_tuning() -> str | None:
    """Supplement: baseline-tuning sensitivity (reviewer points 3 and 8, Nov 2026).
    Stage 1, proxy: every baseline over 16 settings (resolution 128/160/192/224 x dropout 0/0.1/0.2/0.3), same proxy as
    the search (audits/tau8/baseline_tuning/proxy_best.csv; 8 seeds for the four in-space baselines, else 3).
    Stage 2, full training: the settings whose proxy gain clearly exceeded seed noise, 5 seeds, same protocol
    (tuned_test_summary.csv), and the paired group-aware comparison with each tuned baseline replacing its untuned
    original (baseline_tuning/group_aware/)."""
    BT = R8 / "baseline_tuning"
    pb, ts = read_csv(BT / "proxy_best.csv"), read_csv(BT / "tuned_test_summary.csv")
    pt, po = read_csv(BT / "group_aware" / "paired_comparisons.csv"), read_csv(GA8 / "paired_comparisons.csv")
    seeds = read_csv(R8 / "secondary" / "all_seed_test_metrics.csv")
    if any(x is None for x in (pb, ts, pt, po, seeds)):
        return None
    pb = pb.sort_values("n_seeds", ascending=False).drop_duplicates(["dataset", "backbone"])  # 8 seeds where run
    lines = ["\\begin{tabular}{l l r r l r r r r}", "\\toprule",
             " & & \\multicolumn{4}{c}{\\textbf{Proxy (16 settings)}} & \\multicolumn{3}{c}{\\textbf{Full training, test macro-F1}} \\\\",
             "\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}",
             "\\textbf{Dataset} & \\textbf{Baseline} & \\textbf{Seeds} & \\textbf{Fixed rank} & \\textbf{Best setting} & "
             "\\textbf{Gain} & \\textbf{Fixed} & \\textbf{Tuned} & \\textbf{Seed medians} \\\\", "\\midrule"]
    for d in DS:
        g = pb[pb.dataset == d].copy()
        g["name"] = [NAMES[b] for b in g.backbone]
        for i, r in enumerate(g.sort_values("name").itertuples()):
            t = ts[(ts.dataset == d) & ts.model_id.str.startswith(f"baseline__{r.backbone}_r")]
            if len(t):
                fixed_id = f"baseline__{r.backbone}_r224_d0.2"
                fs = seeds[(seeds.dataset == d) & (seeds.model_id == fixed_id)]
                full = (f"{fs[fs.is_locked_seed].test_macro_f1.iloc[0]:.3f} & {t[t.locked].test_macro_f1.iloc[0]:.3f} & "
                        f"{fs.test_macro_f1.median():.3f} $\\rightarrow$ {t.test_macro_f1.median():.3f}")
            else:
                full = "-- & -- & --"
            best = "fixed" if r.best_is_fixed else f"{r.best_resolution}\\,px, {r.best_dropout:.1f}"
            lines.append(f"{DS[d][1] if i == 0 else ''} & {r.name} & {r.n_seeds} & {r.fixed_rank_of_16} & {best} & "
                         f"{r.best_minus_fixed:.3f} & {full} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")

    m = macros
    m["resBtNBaselines"] = str(len(pb)); m["resBtNTopFive"] = str(int((pb.fixed_rank_of_16 <= 5).sum()))
    m["resBtNBestTwoTwoFour"] = str(int((pb.best_resolution == 224).sum()))
    m["resBtGainMax"] = f(pb.best_minus_fixed.max()); m["resBtMinP"] = f(pb.wilcoxon_p.min(), 2)
    m["resBtNRetrained"] = str(ts.model_id.nunique())
    for key, (d, b) in {"TldMnv": ("tea_leaf_disease", "mobilenet_v2"), "TldRes": ("tea_leaf_disease", "resnet18"),
                        "BdMvit": ("tealeafbd", "mobilevit_xxs")}.items():
        t = ts[(ts.dataset == d) & ts.model_id.str.startswith(f"baseline__{b}_r")]
        fs = seeds[(seeds.dataset == d) & (seeds.model_id == f"baseline__{b}_r224_d0.2")]
        m[f"resBt{key}LockedFixed"] = f(fs[fs.is_locked_seed].test_macro_f1.iloc[0])
        m[f"resBt{key}LockedTuned"] = f(t[t.locked].test_macro_f1.iloc[0])
        m[f"resBt{key}MedFixed"] = f(fs.test_macro_f1.median()); m[f"resBt{key}MedTuned"] = f(t.test_macro_f1.median())
        m[f"resBt{key}MedGain"] = f(t.test_macro_f1.median() - fs.test_macro_f1.median())
    # decisions after replacement vs the original family (same datasets)
    po = po[po.dataset.isin(pt.dataset.unique())]
    key = lambda df: df.assign(base=[_arch(c)[0] for c in df.comparison]).set_index(["dataset", "base"]).sort_index()  # noqa: E731
    a, b = key(po), key(pt)
    cols = [c for c in a.columns if c.startswith(("equiv90_group_strat", "equivbonf_group_strat"))]
    changed = int((a[cols] != b[cols]).to_numpy().sum())
    changed += int(((a.p_exact_mcnemar_holm < 0.05) != (b.p_exact_mcnemar_holm < 0.05)).sum())
    changed += int(((a.ci95_low_group_strat > 0) | (a.ci95_high_group_strat < 0)).ne(
        (b.ci95_low_group_strat > 0) | (b.ci95_high_group_strat < 0)).sum())
    m["resBtNDecisionChanges"] = str(changed)
    m["resBtMinHolmP"] = f(pt.p_exact_mcnemar_holm.min(), 2)
    return "\n".join(lines)


def selection_summary(final: dict) -> None:
    """How narrow the eligible set was: eligible configurations and backbone families, the validation margin of
    the selected configuration over the runner-up, and the number of configurations tied at the top."""
    families = {"shufflenet_v2": "ShuffleNetV2", "mobilenetv3_small": "MobileNetV3-Small", "mobilenetv3_large": "MobileNetV3-Large",
                "ghostnet": "GhostNet", "tf_efficientnet_lite": "EfficientNet-Lite"}
    all_fams = set()
    for d, fin in final.items():
        p = ROOT / "runs" / d / "selection" / "selection.candidates.csv"
        if not p.exists():
            continue
        c = pd.read_csv(p)
        e = c[c.eligible == True].sort_values("val_macro_f1_median", ascending=False)  # noqa: E712
        fam = {next((v for k, v in families.items() if b.startswith(k)), b) for b in e.backbone}
        all_fams |= fam
        top = e.val_macro_f1_median.iloc[0]
        macro(d, "EligibleN", str(len(e)))
        macro(d, "SelMargin", top - e.val_macro_f1_median.iloc[1])
        macro(d, "NTiedTop", str(int((e.val_macro_f1_median >= top - 1e-9).sum())))
        macro(d, "SelValFone", top)
    macros["resEligibleFamilies"] = " and ".join(sorted(all_fams))
    macros["resEligibleNFamilies"] = str(len(all_fams))


def table_per_class(final: dict) -> str:
    """Supplement: per-class test results (runs/<ds>/statistics/per_class_metrics.csv): support, F1 (95% bootstrap CI)
    and recall (exact Clopper-Pearson CI) of the selected model, and the median (range) F1 over the 7 baselines.
    Also the low-support sensitivity: change in macro-F1 when classes with < 10 test images are left out."""
    lines = ["\\begin{tabular}{l l r l l l}", "\\toprule",
             "\\textbf{Dataset} & \\textbf{Class} & \\textbf{Test images} & \\textbf{Selected F1 (95\\% CI)} & "
             "\\textbf{Selected recall (95\\% CI)} & \\textbf{Baselines F1, median (range)} \\\\", "\\midrule"]
    low_names, low_change = [], []
    for d in DS:
        p = ROOT / "runs" / d / "statistics" / "per_class_metrics.csv"
        if not final.get(d) or not p.exists():
            lines.append(f"{DS[d][1]} & \\multicolumn{{5}}{{c}}{{{PENDING}}} \\\\"); lines.append("\\midrule")
            continue
        pc = pd.read_csv(p)
        ga = read_csv(GA8 / "per_class_cis.csv")
        if ga is not None:  # group-aware F1 intervals; classes are in label-index order in both files
            g = ga[(ga.dataset == d) & ga.is_selected].sort_values("label_idx")
            s_rows = pc.index[pc.role == "searched"]
            if len(g) != len(s_rows) or not np.array_equal(g.support.to_numpy(), pc.loc[s_rows, "support"].to_numpy()):
                raise ValueError(f"{d}: per-class group-aware results do not align with per_class_metrics.csv")
            pc.loc[s_rows, "f1_ci_low"] = g.f1_ci95_low_group_strat.to_numpy()
            pc.loc[s_rows, "f1_ci_high"] = g.f1_ci95_high_group_strat.to_numpy()
        sel, base = pc[pc.role == "searched"].set_index("class"), pc[pc.role == "baseline"]
        for i, (cls, r) in enumerate(sel.iterrows()):
            b = base[base["class"] == cls].f1
            mark = "$^{\\dagger}$" if r.low_support else ""
            lines.append(f"{DS[d][1] if i == 0 else ''} & {cls}{mark} & {int(r.support)} & "
                         f"{r.f1:.3f} ({r.f1_ci_low:.3f}--{r.f1_ci_high:.3f}) & "
                         f"{r.recall:.3f} ({r.recall_cp_low:.3f}--{r.recall_cp_high:.3f}) & "
                         f"{b.median():.3f} ({b.min():.3f}--{b.max():.3f}) \\\\")
            if r.low_support:
                low_names.append(f"{cls} ({DS[d][1]}, {int(r.support)} test images)")
        lines.append("\\midrule")
        s = ROOT / "runs" / d / "statistics" / "macro_f1_low_support_sensitivity.csv"
        if s.exists() and sel.low_support.any():
            sens = pd.read_csv(s)
            delta = sens.macro_f1_without_low_support - sens.macro_f1_all_classes
            low_change.append(delta.abs().max())
            macro(d, "LowSupportChangeMax", delta.abs().max())
            selrow = sens[sens.role == "searched"].iloc[0]
            macro(d, "SelFoneNoLow", selrow.macro_f1_without_low_support)
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    macros["resLowSupportN"] = str(len(low_names))
    macros["resLowSupportNames"] = "; ".join(low_names) if low_names else "none"
    return "\n".join(lines)


def transfer_selection() -> None:
    """Transfer-aware re-selection (tools/transfer_selection.py, secondary): per source -> target direction, the
    third study dataset is the validation domain. Macros compare the transfer-aware pick with the locked model."""
    p = R8 / "transfer_selection" / "transfer_selection_results.csv"
    if not p.exists():
        return
    r = pd.read_csv(p)
    key = ["source", "target"]
    std = r[r.rule == "standard (locked)"].set_index(key)
    ta = r[r.rule == "transfer-aware"].set_index(key)
    j = std.join(ta, lsuffix="_std", rsuffix="_ta")
    d_target = j.target_test_macro_f1_ta - j.target_test_macro_f1_std
    d_in = j.in_domain_test_macro_f1_ta - j.in_domain_test_macro_f1_std
    # a different checkpoint: another configuration, or the same configuration with another seed
    changed = j[(j.model_id_std != j.model_id_ta) | (d_in.abs() > 1e-9)]
    macros["resTsNDirections"] = str(len(j))
    macros["resTsNChanged"] = str(len(changed))
    macros["resTsNConfigChanged"] = str(int((j.model_id_std != j.model_id_ta).sum()))
    macros["resTsNSmaller"] = str(int((j.params_m_ta < j.params_m_std - 0.01).sum()))
    macros["resTsNTargetUp"] = str(int((d_target > 0.005).sum()))
    macros["resTsNTargetDown"] = str(int((d_target < -0.005).sum()))
    macros["resTsTargetDiffMin"] = f(d_target.min()); macros["resTsTargetDiffMax"] = f(d_target.max())
    macros["resTsTargetDiffMed"] = f(d_target.median())
    macros["resTsInDiffMin"] = f(d_in.min()); macros["resTsInDiffMax"] = f(d_in.max())
    # supplement table: one row per direction, locked vs transfer-aware checkpoint
    lines = ["\\begin{tabular}{l l l r r r r r}", "\\toprule",
             " & & & \\multicolumn{2}{c}{\\textbf{Locked}} & \\multicolumn{3}{c}{\\textbf{Transfer-aware}} \\\\",
             "\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}",
             "\\textbf{Source} & \\textbf{Target} & \\textbf{Val.\\ domain} & In-domain & Target & Model & In-domain & Target \\\\",
             "\\midrule"]
    for (src, tgt), x in j.iterrows():
        lines.append(f"{DS[src][1]} & {DS[tgt][1]} & {DS[x.validation_domain_std][1]} & {x.in_domain_test_macro_f1_std:.3f} & "
                     f"{x.target_test_macro_f1_std:.3f} & {selected_label(x.model_id_ta)} & {x.in_domain_test_macro_f1_ta:.3f} & "
                     f"{x.target_test_macro_f1_ta:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "res_transfer_selection.tex").write_text(
        "% Generated by tools/make_paper_results.py -- do not edit by hand.\n" + "\n".join(lines) + "\n", encoding="utf-8")
    if len(changed):
        macros["resTsParamsChangedMin"] = f(changed.params_m_ta.min(), 2); macros["resTsParamsChangedMax"] = f(changed.params_m_ta.max(), 2)
        macros["resTsLargerN"] = str(int((changed.params_m_ta > changed.params_m_std + 0.01).sum()))


def power_mdd(final: dict) -> None:
    """Minimum detectable difference in macro-F1 (selected minus baseline) at 80 % power, per dataset.

    The standard error of each paired difference is recovered from its 95 % paired-bootstrap interval,
    SE = (high - low) / (2 * 1.96); MDD = (z_{1-a/2} + z_{0.80}) * SE, with a = 0.05 (one comparison) and
    a = 0.05 / 7 (the strictest Holm step). Reported as the median and range over the 7 comparisons."""
    from scipy.stats import norm
    z80 = norm.ppf(0.80)
    for d, fin in final.items():
        pairs = fin.get("pairs")
        if pairs is None or not len(pairs):
            continue
        se = (pairs.macro_f1_ci_high - pairs.macro_f1_ci_low) / (2 * norm.ppf(0.975))
        mdd = (norm.ppf(0.975) + z80) * se
        mdd_holm = (norm.ppf(1 - 0.05 / 14) + z80) * se
        macro(d, "MddMed", mdd.median()); macro(d, "MddMin", mdd.min()); macro(d, "MddMax", mdd.max())
        macro(d, "MddHolmMed", mdd_holm.median())
        macro(d, "AbsDiffMax", pairs.macro_f1_difference.abs().max())


def robustness_by_severity() -> None:
    """Number of baselines with a higher mean corrupted macro-F1 than the selected model at each severity
    (0 = clean): \\res<DS>SelBelowSev<k>, k = 0..5 (Figure fig:robustness)."""
    pc = read_csv(R8 / "robustness" / "robustness_per_condition.csv")
    if pc is None:
        return
    words = ["Zero", "One", "Two", "Three", "Four", "Five"]
    for d in DS:
        g = pc[pc.dataset == d].groupby(["model_id", "severity"]).macro_f1.mean().unstack()
        if g.empty:
            continue
        sel = g.loc[[m for m in g.index if not m.startswith("baseline__")][0]]
        base = g[g.index.str.startswith("baseline__")]
        for s in g.columns:
            macro(d, f"SelBelowSev{words[int(s)]}", str(int((base[s] > sel[s]).sum())))


def robust_selection() -> None:
    for d in DS:
        path = R8 / "robust_selection" / d / "test_result.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        macro(d, "RobModel", selected_label(r["robust_model_id"]))
        macro(d, "RobSame", "yes" if r["same_as_primary"] else "no")
        macro(d, "RobCorrDiff", f(r["corrupted_difference"], 3))
        macro(d, "RobCorrLo", f(r["corrupted_difference_ci95"][0], 3)); macro(d, "RobCorrHi", f(r["corrupted_difference_ci95"][1], 3))
        macro(d, "RobClean", f(r["robust_test_clean_macro_f1"], 3)); macro(d, "RobCleanPrimary", f(r["primary_test_clean_macro_f1"], 3))
        macro(d, "RobCleanP", pcmp(r["clean_mcnemar_p"]))
        macro(d, "RobMce", f(r["robust_mce"], 2)); macro(d, "RobMcePrimary", f(r["primary_mce"], 2))
        macro(d, "RobRank", str(int(r["robust_mce_rank_of_8"])))


# ---------------------------------------------------------------- search algorithms on the completed space
SA_NAMES = {"random": ("Random", "Random search"), "nsga2": ("Nsgatwo", "NSGA-II"), "nsga3": ("Nsgathree", "NSGA-III"),
            "moead_dr": ("Moeaddr", "MOEA/D$^{a}$"), "smsemoa": ("Smsemoa", "SMS-EMOA"), "agemoea": ("Agemoea", "AGE-MOEA"),
            "motpe": ("Motpe", "MOTPE"), "moead": ("Moead", "MOEA/D, original$^{b}$")}


def search_algorithms() -> str | None:
    """Replays of 7 search algorithms on the completed 176-configuration space (tools/replay_search_algorithms.py):
    hypervolume as % of the exhaustive front of each seed, Friedman over 24 (dataset, seed) blocks, two-sided
    Wilcoxon vs random search with Holm correction. Macros \\resSa*; table res_search_algorithms (supplement)."""
    base = R8 / "search_algorithms"
    if not (base / "runs.csv").exists():
        return None
    runs = pd.read_csv(base / "runs.csv")
    vs = pd.read_csv(base / "stats_vs_random.csv").set_index("algorithm")
    # The original pymoo MOEA/D (no duplicate elimination, 39% of the budget) is a sensitivity analysis: its
    # Wilcoxon test comes from the family in which it replaces MOEA/D with duplicate rejection.
    sens_path = base / "stats_vs_random_original_moead.csv"
    if sens_path.exists():
        sens = pd.read_csv(sens_path).set_index("algorithm")
        if "moead" in sens.index:
            vs = pd.concat([vs, sens.loc[["moead"]]])
    dr = runs[runs.algorithm == "moead_dr"]
    if len(dr) and dr.note.notna().all():
        origin = pd.DataFrame([dict(kv.split("=") for kv in n.split(";")) for n in dr.note]).astype(int)
        share = origin.div(origin.sum(axis=1), axis=0) * 100
        macros["resSaDrMatingPct"] = f(share["mating"].median(), 0)
        macros["resSaDrResetPct"] = f(share["reset_mutation"].median(), 0)
        macros["resSaDrImmigrantPct"] = f(share["immigrant"].median(), 0)
        macros["resSaDrImmigrantPctMax"] = f(share["immigrant"].max(), 0)
    summ = json.loads((base / "stats_summary.json").read_text())
    macros["resSaNBlocks"] = str(summ["blocks"])
    macros["resSaFriedmanChi"] = f(summ["friedman_chi2"], 1)
    macros["resSaFriedmanP"] = pcmp(summ["friedman_p"])
    macros["resSaKendallW"] = f(summ["kendall_w"], 2)
    sizes = [json.loads(p.read_text())["pareto_size"] for p in ROOT.glob("runs/*/search/exhaustive/seed_*/summary.json")]
    if sizes:
        macros["resSaCeilingSizeMin"] = str(min(sizes)); macros["resSaCeilingSizeMax"] = str(max(sizes))
    lines = ["\\begin{tabular}{l r r r r r r r}", "\\toprule",
             " & \\multicolumn{4}{c}{\\textbf{Hypervolume, \\% of exhaustive front (median)}} & "
             "\\multicolumn{3}{c}{\\textbf{vs.\\ random search}} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}",
             "\\textbf{Algorithm} & \\textbf{All (range)} & \\textbf{TLD} & \\textbf{BD} & \\textbf{SL} & "
             "\\textbf{Better / worse} & \\textbf{$p_{\\text{Holm}}$} & \\textbf{Evaluations} \\\\", "\\midrule"]
    for alg, (key, name) in SA_NAMES.items():
        g = runs[runs.algorithm == alg]
        if g.empty:
            continue
        pct = g.pct_ceiling
        per = g.groupby("dataset").pct_ceiling.median()
        evals = (g.evaluations / g.budget * 100).median()
        macros[f"resSa{key}PctMed"] = f(pct.median(), 1)
        macros[f"resSa{key}PctMin"] = f(pct.min(), 1)
        macros[f"resSa{key}PctMax"] = f(pct.max(), 1)
        macros[f"resSa{key}EvalPct"] = f(evals, 0)
        if alg in vs.index:
            r = vs.loc[alg]
            macros[f"resSa{key}Better"] = str(int(r.n_better)); macros[f"resSa{key}Worse"] = str(int(r.n_worse))
            macros[f"resSa{key}P"] = pcmp(r.p_holm)
            cmp_cells = f"{int(r.n_better)} / {int(r.n_worse)} & {r.p_holm:.3f}" if r.p_holm >= 0.001 else \
                f"{int(r.n_better)} / {int(r.n_worse)} & $<$0.001"
        else:
            cmp_cells = "-- & --"
        cells = " & ".join(f"{per.get(d, np.nan):.1f}" for d in DS)
        lines.append(f"{name} & {pct.median():.1f} ({pct.min():.1f}--{pct.max():.1f}) & {cells} & {cmp_cells} & {evals:.0f}\\% \\\\")
    others = vs.drop(index=["moead", "moead_dr"], errors="ignore")
    macros["resSaOthersPMin"] = f(others.p_holm.min(), 2)
    macros["resSaNOthers"] = str(len(others))
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- reference models (linear probes)
REF_NAMES = {"dinov2": "DINOv2 ViT-B/14", "clip": "CLIP ViT-B/16", "convnext": "ConvNeXt-T (IN-22k)", "bioclip": "BioCLIP ViT-B/16"}
# Parameter counts of the frozen encoders, as printed by tools/reference_models.py features (millions).
REF_PARAMS = {"dinov2": 85.7, "clip": 85.8, "convnext": 27.8, "bioclip": 86.2}


def reference_models(final: dict) -> str | None:
    """Four large pretrained encoders with linear probes (tools/reference_models.py), evaluated with the study's test,
    transfer and corruption protocol. Outside the 7-baseline comparison family. Macros \\resRef* and \\res<DS>Ref*;
    table res_reference."""
    base = R8 / "reference_models"
    if not (base / "in_domain.csv").exists():
        return None
    ind = pd.read_csv(base / "in_domain.csv")
    rob = pd.read_csv(base / "robustness_summary.csv")
    tr = pd.read_csv(base / "transfer.csv")
    study_tr = read_csv(R8 / "external" / "transfer_results.csv")
    lines = ["\\begin{tabular}{l l r c r r r}", "\\toprule",
             "\\textbf{Dataset} & \\textbf{Model} & \\textbf{Params (M)} & \\textbf{In-domain F1 (95\\% CI)} & "
             "\\textbf{Corrupted F1} & \\textbf{mCE} & \\textbf{Transfer gap} \\\\", "\\midrule"]
    for d in DS:
        a = ind[ind.dataset == d]
        if a.empty:
            continue
        for i, m in enumerate(REF_NAMES):
            r = a[a.model == m].iloc[0]
            rb = rob[(rob.model == m) & (rob.dataset == d)].iloc[0]
            g = tr[(tr.model == m) & (tr.source == d)].transfer_gap
            lines.append(f"{DS[d][1] if i == 0 else ''} & {REF_NAMES[m]} & {REF_PARAMS[m]:.1f} & "
                         f"{r.macro_f1:.3f} ({r.ci_low:.3f}--{r.ci_high:.3f}) & {rb.mean_corrupted_macro_f1:.3f} & "
                         f"{rb.mce:.2f} & {g.min():.2f}--{g.max():.2f} \\\\")
        fin = final.get(d)
        if fin is not None:
            s = fin["test"].raw_macro_f1
            lines.append(f" & \\textit{{Study models (8)}} & 0.35--11.2 & {s.min():.3f}--{s.max():.3f} & "
                         + _study_robust_cells(d, study_tr) + " \\\\")
            macro(d, "StudyFoneMin", s.min()); macro(d, "StudyFoneMax", s.max())
        lines.append("\\midrule")
        macro(d, "RefFoneMin", a.macro_f1.min()); macro(d, "RefFoneMax", a.macro_f1.max())
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    strong = rob[rob.model.isin(["dinov2", "convnext"])].mce
    lang = rob[rob.model.isin(["clip", "bioclip"])].mce
    macros["resRefMceStrongMin"] = f(strong.min(), 2); macros["resRefMceStrongMax"] = f(strong.max(), 2)
    macros["resRefMceLangMin"] = f(lang.min(), 2); macros["resRefMceLangMax"] = f(lang.max(), 2)
    macros["resRefGapMin"] = f(tr.transfer_gap.min(), 2); macros["resRefGapMax"] = f(tr.transfer_gap.max(), 2)
    macros["resRefParamsMin"] = f(min(REF_PARAMS.values()), 0); macros["resRefParamsMax"] = f(max(REF_PARAMS.values()), 0)
    rbs = read_csv(R8 / "robustness" / "robustness_summary.csv")
    if rbs is not None:
        macros["resStudyMceMin"] = f(rbs.mce.min(), 2); macros["resStudyMceMax"] = f(rbs.mce.max(), 2)
    if study_tr is not None:
        best_ref = tr.groupby(["source", "target"]).target_macro_f1.max()
        best_study = study_tr.groupby(["source", "target"]).target_macro_f1.max()
        both = pd.concat([best_ref.rename("ref"), best_study.rename("study")], axis=1).dropna()
        diff = both.ref - both.study
        macros["resRefNDirs"] = str(len(both)); macros["resRefNDirsBetter"] = str(int((diff > 0).sum()))
        macros["resRefBestDiffMin"] = f(diff.min(), 3); macros["resRefBestDiffMax"] = f(diff.max(), 3)
        macros["resRefBestDiffMed"] = f(diff.median(), 3)
    return "\n".join(lines)


def _study_robust_cells(d: str, study_tr) -> str:
    rbs = read_csv(R8 / "robustness" / "robustness_summary.csv")
    a = rbs[rbs.dataset == d] if rbs is not None else pd.DataFrame()
    g = study_tr[study_tr.source == d].transfer_gap if study_tr is not None else pd.Series(dtype=float)
    if a.empty or g.empty:
        return f"{PENDING} & & "
    return (f"{a.mean_corrupted_macro_f1.min():.3f}--{a.mean_corrupted_macro_f1.max():.3f} & "
            f"{a.mce.min():.2f}--{a.mce.max():.2f} & {g.min():.2f}--{g.max():.2f}")


def pooled() -> None:
    """\\resAll<Key>: ranges and counts pooled over the datasets with results, for the abstract and
    conclusion. \\resAllMark expands to \\provisional until all datasets have results; place it once
    after each pooled range or count in the text."""
    have = [d for d in DS if f"res{DS[d][0]}SelFone" in macros]
    if not have:
        return
    macros["resAllMark"] = "" if len(have) == len(DS) else "\\provisional"

    def nums(key):
        out = []
        for d in have:
            v = macros.get(f"res{DS[d][0]}{key}")
            if v is None or v == PENDING:
                return []  # a value missing for any dataset with results makes the pooled value pending
            try:
                out.append(float(v.replace("\\ensuremath{-}", "-")))
            except ValueError:
                pass
        return out

    def put(key, value):
        macros[f"resAll{key}"] = value

    # (pooled key, per-dataset source key, aggregate, decimals)
    for key, src, agg, d in [("DropMin", "DropMin", min, 3), ("DropMax", "DropMax", max, 3),
                             ("HvPMin", "HvP", min, 2), ("HvPMax", "HvP", max, 2),
                             ("TransferGapMin", "TransferGapMin", min, 2), ("TransferGapMax", "TransferGapMax", max, 2),
                             ("SelParamsMin", "SelParams", min, 2), ("SelParamsMax", "SelParams", max, 2),
                             ("PhoneTwoMin", "PhoneTwo", min, 1), ("PhoneTwoMax", "PhoneTwo", max, 1),
                             ("PhoneTwoGalMin", "PhoneTwoGal", min, 1), ("PhoneTwoGalMax", "PhoneTwoGal", max, 1),
                             ("ProxyRhoMin", "ProxyRho", min, 2), ("ProxyRhoMax", "ProxyRho", max, 2),
                             ("RelRobMin", "RelRobMin", min, 2), ("RelRobMax", "RelRobMax", max, 2)]:
        v = nums(src)
        put(key, f(agg(v), d) if v else PENDING)
    for key in ("NSig", "NSigClustered", "NEquivThree", "TransferSelWorse", "TransferSelBetter", "TransferN"):
        v = nums(key)
        put(key, str(int(sum(v))) if v else PENDING)
    both = nums("PhoneTwo") + nums("PhoneTwoGal")  # selected deployed models, both phones
    put("PhoneTwoBothMin", f(min(both), 1) if both else PENDING); put("PhoneTwoBothMax", f(max(both), 1) if both else PENDING)
    ranks = nums("SelMceRank")
    put("SelMceRankMin", str(int(min(ranks))) if ranks else PENDING)
    put("NComparisons", str(7 * len(nums("NSig"))))
    macros["resAllNDatasets"] = str(len(have))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    final = {d: apply_group_aware(load_run(ROOT / "runs", d), GA8, d) for d in DS}
    initial = {d: apply_group_aware(load_run(ROOT / "runs_tau0", d), GA0, d) for d in DS}
    final = {d: v for d, v in final.items() if v and v["test"] is not None}
    initial = {d: v for d, v in initial.items() if v and v["test"] is not None}
    tables = {"res_before_after": table_before_after(final, initial),
              "res_comparison": search_and_comparison(final),
              "res_transfer": table_transfer(),
              "res_robust_shortcut": table_robust_shortcut(),
              "res_xai": table_xai(),
              "res_sanity": table_sanity(),
              "res_edge": table_edge(final),
              "res_latency": table_latency(final),
              "res_literature": table_literature(final, initial),
              "res_cpu_torch": table_cpu_torch(),
              "res_per_class": table_per_class(final)}
    extras(final, initial)
    robust_selection()
    robustness_by_severity()
    power_mdd(final)
    transfer_selection()
    selection_summary(final)
    for name, body in (("res_search_algorithms", search_algorithms()), ("res_reference", reference_models(final)),
                       ("res_seeds", table_seeds()), ("res_group_ci", table_group_ci()),
                       ("res_baseline_tuning", table_baseline_tuning())):
        if body is not None:
            tables[name] = body
    tables["res_selected_summary"] = table_selected_summary()  # last: reads the macros above
    pooled()
    for name, body in tables.items():
        (OUT / f"{name}.tex").write_text(f"% Generated by tools/make_paper_results.py -- do not edit by hand.\n{body}\n", encoding="utf-8")
    header = ["% Generated by tools/make_paper_results.py -- do not edit by hand.",
              "\\providecommand{\\pending}{\\textbf{[pending]}}"]
    body = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    # Every expected macro exists for every dataset; missing ones expand to \pending.
    keys = sorted({k[len("res") + len(DS[d][0]):] for k in macros for d in DS if k.startswith("res" + DS[d][0])})
    for d in DS:
        for k in keys:
            name = f"res{DS[d][0]}{k}"
            if name not in macros:
                body.append(f"\\newcommand{{\\{name}}}{{\\pending}}")
    (OUT / "results_macros.tex").write_text("\n".join(header + body) + "\n", encoding="utf-8")
    done = ", ".join(DS[d][1] for d in final)
    print(f"wrote {len(tables)} tables and {len(body)} macros to {OUT} (final results available for: {done or 'none'})")


if __name__ == "__main__":
    main()
