"""Publication figures, built only from saved results (no training, no inference).

Figures (PDF + 600-dpi PNG, written to figures/paper/):
  fig_search_pareto       evaluated configurations and consolidated Pareto front
  fig_hypervolume         normalized hypervolume vs. evaluations, NSGA-II vs random search
  fig_proxy_fidelity      proxy macro-F1 vs full-training validation macro-F1
  fig_accuracy_efficiency test macro-F1 (95% CI) vs parameters, selected model vs baselines
  fig_confusion           row-normalized confusion matrices of the selected models
  fig_reliability         reliability diagrams (uncalibrated / temperature-scaled)
  fig_transfer            selected-model transfer matrix and all-model transfer strip plot
  fig_tau_sensitivity     duplicate-threshold sensitivity (small multiples, one axis each)
  fig_summary             in-domain vs corrupted vs other-dataset macro-F1 per model (Discussion)
  fig_before_after        test macro-F1 under the initial vs final manifests, every model (Results 4.2)
  fig_search_algorithms   7 search algorithms, hypervolume as % of the exhaustive front (Results 4.3)
  fig_robustness_severity macro-F1 vs corruption severity, study and reference models (Results 4.7)
  fig_latency_accuracy    test macro-F1 vs two-thread latency on both phones, every deployed model (Results 4.9)

Style: reference data-viz palette (blue / orange / aqua, validated), grey for
context, thin marks, hairline solid grid, no dual axes. ``--draft`` stamps
"DRAFT" on every figure; use it until the pending fixes are done.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "paper"
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
# Final (tau*=8) analysis outputs; the tau sensitivity audit runs on the initial-manifest models.
RESULTS = ROOT / "audits" / "tau8"
TAU_OUTCOME = ROOT / "audits" / "tau_sensitivity" / "tau0_final"
# Study datasets by their codes in the paper (TLD/BD/SL, defined in tea.tex); external sets in full.
NAME = {"tea_leaf_disease": "TLD", "tealeafbd": "BD", "sri_lankan": "SL",
        "tea_sickness_kenya": "Kenya (ext.)", "tealeafdiseasebd": "TeaLeafDiseaseBD (ext.)"}
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, CONTEXT = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b0"
DATASET_COLOR = {"tea_leaf_disease": BLUE, "sri_lankan": ORANGE, "tealeafbd": AQUA}
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
# Model names as in the paper's tables (tools/make_paper_results.NAMES)
SHORT = {"ghostnet_100": "GhostNet-1.0", "mobilenet_v2": "MobileNetV2", "mobilenetv3_large_100": "MobileNetV3-L",
         "mobilevit_xxs": "MobileViT-XXS", "resnet18": "ResNet-18", "shufflenet_v2_x0_5": "ShuffleNetV2-0.5",
         "tf_efficientnet_lite0": "EfficientNet-Lite0"}
RANDOM_INIT = {"mobilenetv3_large_075", "ghostnet_050"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.facecolor": SURFACE, "figure.facecolor": "white", "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "savefig.dpi": 600, "pdf.fonttype": 42,
    })


def save(fig, name: str, draft: bool) -> None:
    if draft:
        fig.text(0.995, 0.995, "DRAFT - provisional data", ha="right", va="top", fontsize=6.5, color=MUTED)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {name}")


def short(model_id: str) -> str:
    if not model_id.startswith("baseline__"):
        return "Selected"
    key = model_id.split("baseline__")[1].rsplit("_r", 1)[0]
    return SHORT.get(key, key)


def available(datasets, *parts) -> list:
    return [d for d in datasets if (ROOT / "runs" / d / Path(*parts)).exists()]


# 1. Search Pareto front ---------------------------------------------------------
def fig_search_pareto(draft):
    ds = available(DATASETS, "search", "aggregate", "nsga2_consolidated_candidates.csv")
    fig, axes = plt.subplots(1, len(ds), figsize=(7.1, 2.4), sharey=False)
    for ax, d in zip(np.atleast_1d(axes), ds):
        agg = ROOT / "runs" / d / "search" / "aggregate"
        cand = pd.read_csv(agg / "nsga2_consolidated_candidates.csv")
        front = pd.read_csv(agg / "nsga2_consolidated_pareto.csv")
        ax.scatter(cand["flops_m"], cand["proxy_macro_f1_median"], s=10, color=CONTEXT, lw=0, label="Evaluated configuration")
        ax.scatter(front["flops_m"], front["proxy_macro_f1_median"], s=30, color=BLUE, edgecolor=SURFACE, lw=0.8,
                   label="Consolidated Pareto front", zorder=3)
        ax.set_xscale("log")
        ax.set_title(NAME[d], loc="left")
        ax.set_xlabel("MFLOPs (log scale)")
    np.atleast_1d(axes)[0].set_ylabel("Proxy validation macro-F1")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.06, 1.08), ncol=2, handletextpad=0.3)
    fig.tight_layout()
    save(fig, "fig_search_pareto", False)  # search results are final


# 2. Hypervolume curves ----------------------------------------------------------
def fig_hypervolume(draft):
    ds = available(DATASETS, "search", "search_comparison.csv")
    fig, axes = plt.subplots(1, len(ds), figsize=(7.1, 2.3))
    for ax, d in zip(np.atleast_1d(axes), ds):
        search = ROOT / "runs" / d / "search"
        for alg, color, label in (("nsga2", BLUE, "NSGA-II"), ("random", ORANGE, "Random search")):
            curves = [pd.read_csv(p)["normalized_hypervolume"].to_numpy()
                      for p in sorted((search / alg).glob("seed_*/hypervolume_curve.csv"))]
            n = min(len(c) for c in curves)
            stack = np.vstack([c[:n] for c in curves])
            x = np.arange(1, n + 1)
            ax.fill_between(x, stack.min(0), stack.max(0), color=color, alpha=0.12, lw=0)
            ax.plot(x, stack.mean(0), color=color, label=label)
        report = json.loads((search / "aggregate" / "aggregate_search_report.json").read_text())
        p = report["search_algorithm_comparison"].get("wilcoxon_one_sided_p")
        if p is not None:
            ax.text(0.98, 0.04, f"one-sided Wilcoxon p = {p:.2f}", transform=ax.transAxes, ha="right", fontsize=6.5, color=INK2)
        ax.set_title(NAME[d], loc="left")
        ax.set_xlabel("Unique configurations evaluated")
    np.atleast_1d(axes)[0].set_ylabel("Normalized hypervolume")
    np.atleast_1d(axes)[0].legend(loc="center right")
    fig.tight_layout()
    save(fig, "fig_hypervolume", False)  # search results are final


# 3. Proxy fidelity --------------------------------------------------------------
def fig_proxy_fidelity(draft):
    fidelity = {d: ROOT / "runs" / d / "statistics" / "proxy_fidelity.json" for d in DATASETS}
    sens = pd.read_csv(RESULTS / "secondary" / "pretraining_sensitivity.csv").set_index("dataset")
    ds = [d for d in DATASETS if fidelity[d].exists() and d in sens.index]
    fig, axes = plt.subplots(1, len(ds), figsize=(2.5 * len(ds) + 0.4, 2.4))
    for ax, d in zip(np.atleast_1d(axes), ds):
        t = pd.DataFrame(json.loads(fidelity[d].read_text())["candidate_table"])
        t = t.dropna(subset=["proxy_macro_f1_median", "full_val_macro_f1"])
        ri = t["backbone"].isin(RANDOM_INIT)
        ax.scatter(t.loc[~ri, "proxy_macro_f1_median"], t.loc[~ri, "full_val_macro_f1"], s=26, color=BLUE,
                   edgecolor=SURFACE, lw=0.8, label="ImageNet-pretrained", zorder=3)
        ax.scatter(t.loc[ri, "proxy_macro_f1_median"], t.loc[ri, "full_val_macro_f1"], s=26, facecolor="none",
                   edgecolor=ORANGE, lw=1.2, label="Random initialization", zorder=3)
        r = sens.loc[d]
        ax.text(0.97, 0.04, f"all: ρ = {r.spearman_all:.2f}, τ = {r.kendall_all:.2f}\n"
                            f"pretrained only: ρ = {r.spearman_pretrained_only:.2f}, τ = {r.kendall_pretrained_only:.2f}",
                transform=ax.transAxes, va="bottom", ha="right", fontsize=6.5, color=INK2)
        ax.set_title(NAME[d], loc="left")
        ax.set_xlabel("Proxy macro-F1 (3 epochs, median of 3)")
    np.atleast_1d(axes)[0].set_ylabel("Full-training val. macro-F1\n(median of 5 seeds)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.1, 1.08), ncol=2, handletextpad=0.3)
    fig.tight_layout()
    save(fig, "fig_proxy_fidelity", draft)


def _locked_records(d):
    return [json.loads(p.read_text()) for p in sorted((ROOT / "runs" / d / "test_evaluation").glob("*/seed_*/test_metrics.json"))]


def _place_labels(fig, ax, labels):
    """Direct labels that avoid each other: try offsets in order, keep the first free one."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    taken = []
    inside = ax.get_window_extent(renderer)
    offsets = [(4, 2), (4, -8), (-4, 2), (-4, -8), (4, 10), (4, -16), (-4, 10), (-4, -16), (4, 18), (-4, 18)]
    for text, x, y, selected in sorted(labels, key=lambda t: not t[3]):
        style = dict(fontsize=6.3, color=INK if selected else INK2, fontweight="bold" if selected else "normal")
        for dx, dy in offsets:
            leader = dict(arrowstyle="-", color=AXIS, lw=0.5, shrinkA=0, shrinkB=2) if abs(dy) > 8 else None
            ann = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                              ha="left" if dx > 0 else "right", arrowprops=leader, **style)
            box = ann.get_window_extent(renderer).expanded(1.05, 1.2)
            within = inside.x0 <= box.x0 and box.x1 <= inside.x1 and inside.y0 <= box.y0 and box.y1 <= inside.y1
            if within and not any(box.overlaps(t) for t in taken):
                taken.append(box)
                break
            ann.remove()


# 4. Accuracy-efficiency ---------------------------------------------------------
def fig_accuracy_efficiency(draft):
    from select_model import load_all_seeds_runs

    ds = available(DATASETS, "selection", "selection.json")
    fig, axes = plt.subplots(1, len(ds), figsize=(3.4 * len(ds), 2.7))
    for ax, d in zip(np.atleast_1d(axes), ds):
        params = load_all_seeds_runs(ROOT / "runs" / d / "final").groupby("model_id")["params_m"].median()
        labels = []
        for rec in _locked_records(d):
            ci = rec["raw_confidence_intervals"]["macro_f1"]
            f1, p = rec["raw_metrics"]["macro_f1"], params[rec["model_id"]]
            selected = not rec["model_id"].startswith("baseline__")
            color = BLUE if selected else "#6f6e69"
            ax.errorbar(p, f1, yerr=[[f1 - ci["lower"]], [ci["upper"] - f1]], fmt="o", ms=5 if selected else 4,
                        color=color, mec=SURFACE, mew=0.8, elinewidth=0.8, capsize=0, zorder=3 if selected else 2)
            labels.append((short(rec["model_id"]), p, f1, selected))
        ax.set_xscale("log")
        ax.set_title(NAME[d], loc="left")
        ax.set_xlabel("Parameters (M, log scale)")
        _place_labels(fig, ax, labels)
    np.atleast_1d(axes)[0].set_ylabel("Test macro-F1 (95% bootstrap CI)")
    fig.tight_layout()
    save(fig, "fig_accuracy_efficiency", draft)


def _local(recorded) -> Path:
    """Map an absolute path from a run record into this project (from runs/, runs_tau0/ or audits/ on)."""
    p = Path(str(recorded).replace("\\", "/"))
    if p.exists():
        return p
    for anchor in ("runs", "runs_tau0", "audits"):
        if anchor in p.parts:
            return ROOT.joinpath(*p.parts[p.parts.index(anchor):])
    return p


def _selected_predictions(d):
    sel = json.loads((ROOT / "runs" / d / "selection" / "selection.json").read_text())["selected_model_id"]
    rec = next(r for r in _locked_records(d) if r["model_id"] == sel)
    return np.load(_local(rec["predictions"]), allow_pickle=False)


# 5. Confusion matrices ----------------------------------------------------------
def fig_confusion(draft):
    ds = available(DATASETS, "selection", "selection.json")
    fig, axes = plt.subplots(1, len(ds), figsize=(3.3 * len(ds), 3.0))
    for ax, d in zip(np.atleast_1d(axes), ds):
        z = _selected_predictions(d)
        names = [str(n) for n in z["class_names"]]
        k = len(names)
        cm = np.bincount(z["y_true"] * k + z["logits"].argmax(1), minlength=k * k).reshape(k, k)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                if cm[i, j]:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6.5,
                            color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(k), names, rotation=40, ha="right")
        ax.set_yticks(range(k), names)
        ax.grid(False)
        ax.set_title(NAME[d], loc="left")
        ax.set_xlabel("Predicted")
    np.atleast_1d(axes)[0].set_ylabel("True")
    fig.tight_layout()
    save(fig, "fig_confusion", draft)


# 6. Reliability diagrams --------------------------------------------------------
def _reliability(y, probs, bins=15, min_count=10):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.sum() >= min_count:
            out.append((conf[m].mean(), (pred[m] == y[m]).mean(), m.sum()))
    return np.array(out)


def fig_reliability(draft):
    ds = available(DATASETS, "selection", "selection.json")
    calib = pd.read_csv(RESULTS / "secondary" / "calibration_identifiability.csv")
    fig, axes = plt.subplots(1, len(ds), figsize=(2.6 * len(ds) + 0.4, 2.6))
    for ax, d in zip(np.atleast_1d(axes), ds):
        z = _selected_predictions(d)
        sel = json.loads((ROOT / "runs" / d / "selection" / "selection.json").read_text())["selected_model_id"]
        row = calib[(calib["dataset"] == d) & (calib["model_id"] == sel)]
        identifiable = bool(row["calibration_identifiable"].iloc[0]) if len(row) else True
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
        lows = []
        series = [("probabilities", BLUE, "Uncalibrated")]
        if identifiable:
            series.append(("calibrated_probabilities", ORANGE, "Temperature-scaled"))
        for key, color, label in series:
            r = _reliability(z["y_true"], z[key])
            lows.append(min(r[:, 0].min(), r[:, 1].min()) - 0.03)
            ax.plot(r[:, 0], r[:, 1], color=color, lw=1.0, alpha=0.6)
            ax.scatter(r[:, 0], r[:, 1], s=8 + 60 * np.sqrt(r[:, 2] / r[:, 2].max()), color=color,
                       edgecolor=SURFACE, lw=0.6, label=label, zorder=3)
        if not identifiable:
            ax.text(0.97, 0.04, "Temperature scaling not estimable\n(0 validation errors)", transform=ax.transAxes,
                    va="bottom", ha="right", fontsize=6.5, color=INK2)
        low = np.floor(min(lows) * 20) / 20 if lows else 0.0
        ax.set_xlim(low, 1.0); ax.set_ylim(low, 1.01)
        ax.set_title(NAME[d], loc="left")
        ax.set_xlabel("Confidence")
    np.atleast_1d(axes)[0].set_ylabel("Accuracy (bins with >=10 images)")
    np.atleast_1d(axes)[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig_reliability", draft)


# 7. Transfer ----------------------------------------------------------------------
def fig_transfer(draft, transfer_csv: Path):
    if not transfer_csv.exists():
        print(f"skip fig_transfer: {transfer_csv} not found")
        return
    t = pd.read_csv(transfer_csv)
    sources = [d for d in DATASETS if d in set(t["source"])]
    targets = [d for d in DATASETS if d in set(t["target"])] + sorted(set(t["target"]) - set(DATASETS))
    sel = t[t["is_selected"]]
    matrix = np.full((len(sources), len(targets)), np.nan)
    for i, s in enumerate(sources):
        for j, g in enumerate(targets):
            v = sel[(sel["source"] == s) & (sel["target"] == g)]["target_macro_f1"]
            if len(v):
                matrix[i, j] = v.iloc[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.8), gridspec_kw={"width_ratios": [1, 1.5]})
    ax1.imshow(np.nan_to_num(matrix, nan=0), cmap=SEQUENTIAL, vmin=0, vmax=1)
    for i in range(len(sources)):
        for j in range(len(targets)):
            text = "–" if np.isnan(matrix[i, j]) else f"{matrix[i, j]:.2f}"
            ax1.text(j, i, text, ha="center", va="center", fontsize=7,
                     color="white" if (not np.isnan(matrix[i, j]) and matrix[i, j] > 0.55) else INK)
    ax1.set_xticks(range(len(targets)), [NAME.get(g, g) for g in targets], rotation=30, ha="right")
    ax1.set_yticks(range(len(sources)), [NAME[s] for s in sources])
    ax1.grid(False)
    ax1.set_xlabel("Target"); ax1.set_ylabel("Source")
    ax1.set_title("Selected model, target macro-F1", loc="left")
    pairs = [(s, g) for s in sources for g in targets if not sel[(sel["source"] == s) & (sel["target"] == g)].empty]
    for k, (s, g) in enumerate(pairs):
        rows = t[(t["source"] == s) & (t["target"] == g)]
        base = rows[~rows["is_selected"]]
        ax2.scatter(base["target_macro_f1"], np.full(len(base), k), s=16, color=CONTEXT, lw=0,
                    label="Baselines" if k == 0 else None, zorder=2)
        s_row = rows[rows["is_selected"]].iloc[0]
        ax2.scatter(s_row["target_macro_f1"], k, s=34, color=BLUE, edgecolor=SURFACE, lw=0.8,
                    label="Selected model" if k == 0 else None, zorder=3)
        ax2.scatter(s_row["in_domain_macro_f1_same_classes"], k, s=26, marker="|", color=INK2, lw=1.2,
                    label="Selected, in-domain (same classes)" if k == 0 else None, zorder=3)
    ax2.set_yticks(range(len(pairs)), [f"{NAME[s]} → {NAME.get(g, g)}" for s, g in pairs])
    ax2.invert_yaxis()
    ax2.set_xlabel("Macro-F1 on shared classes")
    ax2.set_title("All locked models", loc="left")
    ax2.legend(loc="lower left", bbox_to_anchor=(0, -0.42), ncol=3, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "fig_transfer", draft)


# 8. Tau sensitivity ---------------------------------------------------------------
def fig_tau_sensitivity(draft):
    m = pd.concat([pd.read_csv(f) for f in sorted(TAU_OUTCOME.glob("hash_only*/tau_outcome_metrics.csv"))], ignore_index=True)
    sel = m[m["is_selected"]]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.2))
    panels = [("n_test_removed", "Test images in split-crossing groups"),
              ("cross_label_merges", "Merged pairs with different labels"),
              ("macro_f1", "Selected-model test macro-F1")]
    for ax, (col, title) in zip(axes, panels):
        for d in [x for x in DATASETS if x in set(sel["dataset"])]:
            s = sel[sel["dataset"] == d].sort_values("tau")
            ax.plot(s["tau"], s[col], color=DATASET_COLOR[d], marker="o", ms=3.5, mec=SURFACE, mew=0.6, label=NAME[d])
        ax.set_title(title, loc="left")
        ax.set_xlabel("Hamming threshold τ (bits of 256)")
        if col != "macro_f1":
            from matplotlib.ticker import MaxNLocator
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_tau_sensitivity", draft)


# 9. Summary: in-domain vs corrupted vs other datasets -----------------------------
def fig_summary(draft, transfer_csv: Path):
    """One row per locked model and dataset: in-domain test macro-F1, mean macro-F1 under the 8 corruptions and
    mean target macro-F1 on the four other datasets (two study, two external; shared classes). The gap along a row
    is what in-domain accuracy hides. Marker shape doubles the colour (print, colour vision deficiency)."""
    rob = pd.read_csv(RESULTS / "robustness" / "robustness_summary.csv")
    tr = pd.read_csv(transfer_csv)
    ds = [d for d in DATASETS if (ROOT / "runs" / d / "statistics" / "test_summary.csv").exists()]
    order = ["Selected"] + sorted(SHORT[k] for k in SHORT)  # fixed row order in every panel
    series = [("In-domain test", BLUE, "o"), ("Corrupted (mean of 8)", ORANGE, "s"),
              ("Other datasets (mean of 4)", AQUA, "^")]
    fig, axes = plt.subplots(1, len(ds), figsize=(7.1, 2.9), sharey=True)
    for ax, d in zip(np.atleast_1d(axes), ds):
        test = pd.read_csv(ROOT / "runs" / d / "statistics" / "test_summary.csv")
        vals = {}
        for _, r in test.iterrows():
            m = r.model_id
            corr = rob[(rob.dataset == d) & (rob.model_id == m)].mean_corrupted_macro_f1
            other = tr[(tr.source == d) & (tr.model_id == m)].target_macro_f1
            vals[short(m)] = (r.raw_macro_f1, corr.iloc[0] if len(corr) else np.nan, other.mean() if len(other) else np.nan)
        for y, name in enumerate(order):
            v = vals[name]
            ax.plot([np.nanmin(v), np.nanmax(v)], [y, y], color=GRID, lw=1.2, zorder=1, solid_capstyle="butt")
            for (label, color, marker), x in zip(series, v):
                ax.scatter(x, y, s=26, color=color, marker=marker, edgecolor=SURFACE, lw=0.6, zorder=3,
                           label=label if y == 0 else None)
        ax.set_title(NAME[d], loc="left")
        ax.set_xlim(0.2, 1.02)
        ax.set_xlabel("Macro-F1")
        ax.grid(axis="y", visible=False)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(order)))
    ax0.set_yticklabels(order)
    ax0.get_yticklabels()[0].set_fontweight("bold")
    ax0.invert_yaxis()
    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.12, 1.07), ncol=3, handletextpad=0.2)
    fig.tight_layout()
    save(fig, "fig_summary", draft)


# 10. Effect of the leakage audit: initial vs final manifests ----------------------
def fig_before_after(draft):
    """Test macro-F1 of every locked model under the initial (tau = 0) and final (tau* = 8) manifests, one row per
    model. The grey segment is the change; the selected model is the one chosen under each protocol."""
    ds = [d for d in DATASETS if (ROOT / "runs" / d / "statistics" / "test_summary.csv").exists()
          and (ROOT / "runs_tau0" / d / "statistics" / "test_summary.csv").exists()]
    order = ["Selected"] + sorted(SHORT.values())
    fig, axes = plt.subplots(1, len(ds), figsize=(7.1, 2.7), sharey=True)
    for ax, d in zip(np.atleast_1d(axes), ds):
        vals = {}
        for key, root in (("initial", "runs_tau0"), ("final", "runs")):
            t = pd.read_csv(ROOT / root / d / "statistics" / "test_summary.csv")
            for _, r in t.iterrows():
                vals.setdefault(short(r.model_id), {})[key] = r.raw_macro_f1
        for y, name in enumerate(order):
            a, b = vals[name]["initial"], vals[name]["final"]
            ax.plot([a, b], [y, y], color=GRID, lw=1.6, zorder=1, solid_capstyle="butt")
            ax.scatter(a, y, s=24, marker="s", color=ORANGE, edgecolor=SURFACE, lw=0.6, zorder=3,
                       label="Initial manifests (leaky)" if y == 0 else None)
            ax.scatter(b, y, s=28, marker="o", color=BLUE, edgecolor=SURFACE, lw=0.6, zorder=4,
                       label="Final manifests (leakage-controlled)" if y == 0 else None)
        ax.set_title(NAME[d], loc="left")
        ax.set_xlim(0.85, 1.005)
        ax.set_xlabel("Test macro-F1")
        ax.grid(axis="y", visible=False)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(order)))
    ax0.set_yticklabels(order)
    ax0.get_yticklabels()[0].set_fontweight("bold")
    ax0.invert_yaxis()
    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.12, 1.07), ncol=2, handletextpad=0.2)
    fig.tight_layout()
    save(fig, "fig_before_after", draft)


# 11. Search algorithms on the completed configuration space -----------------------
def fig_search_algorithms(draft):
    """Final hypervolume of each replayed run as % of the exhaustive front of its (dataset, seed) block; one dot per
    block, colour and shape by dataset; black tick = median over the 24 blocks."""
    path = RESULTS / "search_algorithms" / "runs.csv"
    if not path.exists():
        print("search_algorithms: no runs.csv, skipped")
        return
    runs = pd.read_csv(path)
    # moead_dr: MOEA/D with duplicate rejection (full budget, main comparison); moead: the standard pymoo MOEA/D,
    # which stalled at 39% of its budget (sensitivity analysis, drawn last).
    names = {"random": "Random search", "nsga2": "NSGA-II", "nsga3": "NSGA-III", "moead_dr": "MOEA/D",
             "smsemoa": "SMS-EMOA", "agemoea": "AGE-MOEA", "motpe": "MOTPE", "moead": "MOEA/D, original"}
    names = {a: n for a, n in names.items() if (runs.algorithm == a).any()}
    order = (["random"] + sorted((a for a in names if a not in ("random", "moead")),
                                 key=lambda a: -runs[runs.algorithm == a].pct_ceiling.median())
             + (["moead"] if "moead" in names else []))
    markers = {"tea_leaf_disease": "o", "tealeafbd": "^", "sri_lankan": "s"}
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    for y, alg in enumerate(order):
        g = runs[runs.algorithm == alg]
        for d in DATASETS:
            h = g[g.dataset == d]
            ax.scatter(h.pct_ceiling, y + rng.uniform(-0.18, 0.18, len(h)), s=14, marker=markers[d],
                       color=DATASET_COLOR[d], edgecolor=SURFACE, lw=0.4, zorder=3, alpha=0.9,
                       label=NAME[d] if y == 0 else None)
        ax.plot([g.pct_ceiling.median()] * 2, [y - 0.32, y + 0.32], color=INK, lw=1.4, zorder=4,
                label="Median" if y == 0 else None, solid_capstyle="butt")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[a] for a in order])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Hypervolume (% of exhaustive front)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=4, handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "fig_search_algorithms", draft)


# 12. Robustness: macro-F1 against corruption severity ------------------------------
def fig_robustness_severity(draft):
    """Mean macro-F1 over the 8 corruptions at each severity (0 = clean test images): the selected model, the 7
    baselines and the 4 reference models (linear probes, 224 px)."""
    pc = pd.read_csv(RESULTS / "robustness" / "robustness_per_condition.csv")
    ref_path = RESULTS / "reference_models" / "robustness_per_condition.csv"
    ref = pd.read_csv(ref_path) if ref_path.exists() else None
    ref_clean = pd.read_csv(RESULTS / "reference_models" / "in_domain.csv") if ref is not None else None
    ds = [d for d in DATASETS if (pc.dataset == d).any()]
    fig, axes = plt.subplots(1, len(ds), figsize=(7.1, 2.5), sharey=True)
    for ax, d in zip(np.atleast_1d(axes), ds):
        p = pc[pc.dataset == d]
        curves = p.groupby(["model_id", "severity"]).macro_f1.mean().unstack()
        if ref is not None:
            for m, g in ref[ref.dataset == d].groupby("model"):
                c = g.groupby("severity").macro_f1.mean()
                c.loc[0] = ref_clean[(ref_clean.model == m) & (ref_clean.dataset == d)].macro_f1.iloc[0]
                c = c.sort_index()
                lang = m in ("clip", "bioclip")  # language-supervised encoders vs DINOv2 / ConvNeXt-T
                ax.plot(c.index, c.values, color=ORANGE if lang else AQUA, lw=1.1, ls=(0, (3, 1.5)), zorder=2,
                        label=("Reference: CLIP, BioCLIP" if m == "clip" else
                               "Reference: DINOv2, ConvNeXt-T" if m == "dinov2" else None))
        first = True
        for m, row in curves.iterrows():
            if m.startswith("baseline__"):
                ax.plot(row.index, row.values, color=CONTEXT, lw=1.0, zorder=2, label="Baselines (7)" if first else None)
                first = False
        sel = [m for m in curves.index if not m.startswith("baseline__")][0]
        ax.plot(curves.columns, curves.loc[sel].values, color=BLUE, lw=2.0, marker="o", ms=4, mec=SURFACE, mew=0.6,
                zorder=4, label="Selected")
        ax.set_title(NAME[d], loc="left")
        ax.set_xticks(range(6))
        ax.set_xticklabels(["Clean", "1", "2", "3", "4", "5"])
        ax.set_xlabel("Corruption severity")
        ax.set_ylim(0.25, 1.0)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_ylabel("Macro-F1 (mean of 8 corruptions)")
    handles, labels = ax0.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: ["Selected", "Baselines (7)", "Reference: DINOv2, ConvNeXt-T", "Reference: CLIP, BioCLIP"].index(labels[i]))
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", bbox_to_anchor=(0.06, 1.07), ncol=4,
               handletextpad=0.3)
    fig.tight_layout()
    save(fig, "fig_robustness_severity", draft)


# 13. Accuracy vs on-device latency on two phones ----------------------------------
PHONE_SESSIONS = [("Redmi Note 14", ROOT / "runs" / "export" / "android_session_2026-10-14_all", BLUE, "o"),
                  ("Galaxy A54", ROOT / "runs" / "export" / "android_session_2026-11-16_samsung_a54", ORANGE, "s")]


def _deployed_session_ids(d):
    """(model_id, phone-session id of its deployed LiteRT variant) for the selected model and the 7 baselines."""
    sel = json.loads((ROOT / "runs" / d / "selection" / "selection.json").read_text())
    code = NAME[d].lower()
    run = ROOT / "runs" / "export" / sel["selected_model_id"] / f"seed_{sel['selected_seed']}"
    v = json.loads((run / "conversion_parity.json").read_text())["deployed_variant"]
    out = [(sel["selected_model_id"], f"{code}_tau8_{sel['selected_model_id']}_s{sel['selected_seed']}_{v}")]
    for par in sorted((ROOT / "runs" / "export" / "baselines" / d).glob("*/seed_*/conversion_parity.json")):
        m, sd = par.parent.parent.name, par.parent.name.replace("seed_", "s")
        out.append((m, f"bl_{code}_tau8_{m}_{sd}_{json.loads(par.read_text())['deployed_variant']}"))
    return out


def fig_latency_accuracy(draft):
    """Two-thread latency of every deployed locked model on both phones (one session each, same model files), one
    row per model in a fixed order, with its test macro-F1 at the end of the row. A thin line joins a model's two
    measurements; marker shape doubles the colour (print, colour vision deficiency)."""
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    sessions = [(n, pd.read_csv(p / "latency_summary.csv", index_col="model_id"), c, mk)
                for n, p, c, mk in PHONE_SESSIONS if (p / "latency_summary.csv").exists()]
    ds = [d for d in DATASETS if (ROOT / "runs" / d / "statistics" / "test_summary.csv").exists()]
    if len(sessions) < 2 or not ds:
        print("skip latency_accuracy: needs both phone sessions"); return
    order = ["Selected"] + sorted(SHORT[k] for k in SHORT)  # fixed row order in every panel, as in fig_summary
    fig, axes = plt.subplots(1, len(ds), figsize=(7.1, 2.9), sharey=True)
    for ax, d in zip(np.atleast_1d(axes), ds):
        f1 = pd.read_csv(ROOT / "runs" / d / "statistics" / "test_summary.csv").set_index("model_id").raw_macro_f1
        for m, sid in _deployed_session_ids(d):
            if m not in f1.index or any(sid not in s.index for _, s, _, _ in sessions):
                continue
            y, selected = order.index(short(m)), not m.startswith("baseline__")
            xs = [s.loc[sid, "p50_2t"] for _, s, _, _ in sessions]
            ax.plot(xs, [y, y], color=INK2 if selected else GRID, lw=1.2, zorder=1, solid_capstyle="butt")
            for (name, _, color, marker), x in zip(sessions, xs):
                ax.scatter(x, y, s=28 if selected else 22, color=color, marker=marker, edgecolor=SURFACE, lw=0.7,
                           zorder=3, label=name if y == 0 else None)
            ax.annotate(f"{f1[m]:.3f}", xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=6.3, color=INK if selected else INK2,
                        fontweight="bold" if selected else "normal", annotation_clip=False)
        ax.set_xscale("log")
        ax.set_xlim(1.2, 30)
        ax.xaxis.set_major_locator(FixedLocator([1.5, 2, 3, 5, 10, 20]))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(NAME[d], loc="left")
        ax.annotate("F1", xy=(1.0, 1.0), xycoords="axes fraction", xytext=(4, 2), textcoords="offset points",
                    fontsize=6.3, color=MUTED, annotation_clip=False)
        ax.set_xlabel("Latency, 2 threads (ms, log)")
        ax.grid(axis="y", visible=False)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(order)))
    ax0.set_yticklabels(order)
    ax0.get_yticklabels()[0].set_fontweight("bold")
    ax0.invert_yaxis()
    handles, names = ax0.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.12, 1.07), ncol=2, handletextpad=0.2)
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig_latency_accuracy", draft)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draft", action="store_true", help="Stamp every figure as provisional")
    parser.add_argument("--transfer-csv", type=Path, default=RESULTS / "external" / "transfer_results.csv")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    style()
    figures = {"search_pareto": fig_search_pareto, "hypervolume": fig_hypervolume, "proxy_fidelity": fig_proxy_fidelity,
               "accuracy_efficiency": fig_accuracy_efficiency, "confusion": fig_confusion,
               "reliability": fig_reliability, "transfer": lambda d: fig_transfer(d, args.transfer_csv),
               "tau_sensitivity": fig_tau_sensitivity, "summary": lambda d: fig_summary(d, args.transfer_csv),
               "before_after": fig_before_after, "search_algorithms": fig_search_algorithms,
               "robustness_severity": fig_robustness_severity, "latency_accuracy": fig_latency_accuracy}
    for name, fn in figures.items():
        if not args.only or name in args.only:
            fn(args.draft)


if __name__ == "__main__":
    main()
