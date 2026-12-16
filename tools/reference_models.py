"""Reference models: is the cross-dataset collapse a small-model problem or a data problem?

Four large pretrained models, each representing one way of learning visual features, are evaluated with a linear
probe (frozen backbone, linear classifier) under exactly the protocol of the study models:

  dinov2    DINOv2 ViT-B/14, self-supervised (timm vit_base_patch14_dinov2.lvd142m, run at 224 px)
  clip      CLIP ViT-B/16, language-supervised, OpenAI weights (timm vit_base_patch16_clip_224.openai, image tower)
  convnext  ConvNeXt-T, supervised on ImageNet-22k (timm convnext_tiny.fb_in22k)
  bioclip   BioCLIP ViT-B/16, language-supervised on the TreeOfLife-10M organism images (open_clip hf-hub:imageomics/bioclip)

They are reference models, not deployment candidates (21-86 M parameters, beyond the deployment limits): they are kept
outside the comparison family of the 7 baselines and evaluated on
  * the in-domain test split (macro-F1, 95% bootstrap interval),
  * transfer to the other two study datasets and the two external datasets (shared classes; source probabilities
    summed per canonical class; target images that duplicate source training/validation images excluded), and
  * the 8 corruptions x 5 severities of tools/robustness_eval.py (mCE relative to ResNet-18, as for the study models).
Geometry and corruptions are those of the study's 224 px models: working copy with a short side of round(1.14 x 224),
corrupted there (pixel parameters scaled from 256 px), centre crop 224; each model uses its own input normalization.

Linear probe: features from the pretrained pooled embedding (no classifier head), standardized on the training split;
L2-regularized multinomial logistic regression with class-balanced weights (the study models use class-weighted
losses); C chosen on validation macro-F1 from {0.001, 0.01, 0.1, 1, 10}. The probe is deterministic, so one run per
model and dataset replaces the 5 training seeds of the study models.

  python tools/reference_models.py features   [--models ...] [--limit 20 --device cpu]   # extract and cache features
  python tools/reference_models.py evaluate   [--models ...]                              # probes, transfer, corruptions
Outputs: audits/tau8/reference_models/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

OUT = ROOT / "audits" / "tau8" / "reference_models"
FEAT = OUT / "features"
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
EXTERNALS = ["tea_sickness_kenya", "tealeafdiseasebd"]
MODELS = {
    "dinov2": ("timm", "vit_base_patch14_dinov2.lvd142m"),
    "clip": ("timm", "vit_base_patch16_clip_224.openai"),
    "convnext": ("timm", "convnext_tiny.fb_in22k"),
    "bioclip": ("open_clip", "hf-hub:imageomics/bioclip"),
}
RES = 224
SIDE = int(round(RES * 1.14))
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
TAU = 8


# ------------------------------------------------------------------ models
class Encoder:
    def __init__(self, name: str, device):
        import torch
        kind, ident = MODELS[name]
        self.name, self.device = name, device
        if kind == "timm":
            import timm
            kwargs = {"img_size": RES} if "dinov2" in ident else {}
            self.model = timm.create_model(ident, pretrained=True, num_classes=0, **kwargs)
            cfg = self.model.pretrained_cfg
            mean, std = cfg["mean"], cfg["std"]
        else:
            import open_clip
            model, _, _ = open_clip.create_model_and_transforms(ident)
            self.model = model.visual
            mean, std = open_clip.OPENAI_DATASET_MEAN, open_clip.OPENAI_DATASET_STD
        self.model.eval().to(device)
        self.mean = torch.tensor(mean).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor(std).view(1, 3, 1, 1).to(device)
        self.n_params = sum(p.numel() for p in self.model.parameters()) / 1e6

    def encode(self, images, batch=64) -> np.ndarray:
        """images: PIL working copies (short side SIDE); centre crop RES, model normalization, pooled embedding."""
        import torch
        from torchvision.transforms import functional as TF
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), batch):
                x = torch.stack([TF.to_tensor(TF.center_crop(im, RES)) for im in images[i:i + batch]]).to(self.device)
                f = self.model((x - self.mean) / self.std)
                out.append(f.float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)


# ------------------------------------------------------------------ data
def study_rows(ds: str, split: str) -> pd.DataFrame:
    from data import load_manifest
    m = load_manifest(ROOT / "data" / "manifests" / f"{ds}.csv", verify_paths=False)
    rows = m[m["include"] & (m["split"] == split)]
    if split != "train":
        rows = rows[~rows["is_augmented"]]
    return rows.sort_values("sample_id").reset_index(drop=True)


def external_rows(ds: str) -> pd.DataFrame:
    from data import load_manifest
    m = load_manifest(ROOT / "data" / "external_manifests" / f"{ds}.csv", verify_paths=False)
    return m[m["include"]].sort_values("sample_id").reset_index(drop=True)


def working_copies(paths) -> list:
    from robustness_eval import _working_copy
    return [_working_copy(p, SIDE) for p in paths]


def feature_sets(limit: int | None):
    """(key, rows) for every image set needed: study train/val/test and the external sets."""
    for ds in DATASETS:
        for split in ("train", "val", "test"):
            rows = study_rows(ds, split)
            yield f"{ds}__{split}", rows.head(limit) if limit else rows
    for ext in EXTERNALS:
        rows = external_rows(ext)
        yield f"{ext}__all", rows.head(limit) if limit else rows


def cmd_features(args) -> None:
    import torch
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    FEAT.mkdir(parents=True, exist_ok=True)
    encoders = {name: Encoder(name, device) for name in args.models}
    for name, enc in encoders.items():
        print(f"{name}: {enc.n_params:.1f} M parameters", flush=True)
    for key, rows in feature_sets(args.limit):
        todo = [n for n in args.models if not (FEAT / f"{n}__{key}.npz").exists()]
        if not todo:
            continue
        images = working_copies(rows["path"])
        for name in todo:
            np.savez_compressed(FEAT / f"{name}__{key}.npz", features=encoders[name].encode(images),
                                sample_id=rows["sample_id"].to_numpy(), label=rows["label"].to_numpy())
        print(f"{key}: {len(rows)} images", flush=True)
    # corrupted test images: generated once per condition and shared by all models
    from robustness_eval import SEVERITY, _rng, corrupt
    for ds in DATASETS:
        rows = study_rows(ds, "test")
        rows = rows.head(args.limit) if args.limit else rows
        todo = [n for n in args.models if not (FEAT / f"{n}__{ds}__corrupted.npz").exists()]
        if not todo:
            continue
        clean = working_copies(rows["path"])
        store = {n: {} for n in todo}
        for corruption in SEVERITY:
            for severity in range(1, 6):
                imgs = [corrupt(im, corruption, severity, _rng(sid, corruption, severity), SIDE / 256)
                        for im, sid in zip(clean, rows["sample_id"])]
                for n in todo:
                    store[n][f"{corruption}|{severity}"] = encoders[n].encode(imgs)
            print(f"{ds}: {corruption} done", flush=True)
        for n in todo:
            np.savez_compressed(FEAT / f"{n}__{ds}__corrupted.npz", sample_id=rows["sample_id"].to_numpy(), **store[n])


# ------------------------------------------------------------------ evaluation
def load_feat(name: str, key: str):
    z = np.load(FEAT / f"{name}__{key}.npz", allow_pickle=True)
    return z["features"], z["label"], z["sample_id"]


def fit_probe(name: str, ds: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from external_test import _macro_f1
    Xtr, ytr, _ = load_feat(name, f"{ds}__train")
    Xva, yva, _ = load_feat(name, f"{ds}__val")
    # the dataset's full class list (as label_idx in the manifest), not only the classes seen in training
    from data import load_manifest
    m = load_manifest(ROOT / "data" / "manifests" / f"{ds}.csv", verify_paths=False)
    idx = dict(m.drop_duplicates("label").set_index("label")["label_idx"].astype(int).items())
    k = len(idx)
    ytr_i, yva_i = np.array([idx[c] for c in ytr]), np.array([idx[c] for c in yva])
    scaler = StandardScaler().fit(Xtr)

    def proba(clf, X):
        """Probabilities with one column per class of the dataset (zeros for classes absent from training)."""
        p = np.zeros((len(X), k))
        p[:, clf.classes_] = clf.predict_proba(scaler.transform(X))
        return p

    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(scaler.transform(Xtr), ytr_i)
        f1 = _macro_f1(yva_i, proba(clf, Xva).argmax(1), k)
        if best is None or f1 > best[0] + 1e-12:
            best = (f1, C, clf)
    clf = best[2]
    return {"proba": lambda X: proba(clf, X), "C": best[1], "val_macro_f1": best[0], "class_to_idx": idx}


def bootstrap_ci(y, pred, k, n=2000, seed=2026):
    from external_test import _macro_f1
    rng = np.random.default_rng(seed)
    vals = [_macro_f1(y[s], pred[s], k) for s in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cmd_evaluate(args) -> None:
    from data import normalize_name
    from external_test import _decontaminate, _macro_f1, _restrict, load_taxonomy
    from robustness_eval import SEVERITY
    taxonomy = load_taxonomy()
    rob_ref = pd.read_csv(ROOT / "audits" / "tau8" / "robustness" / "robustness_per_condition.csv")
    rob_ref = rob_ref[(rob_ref.model_id == "baseline__resnet18_r224_d0.2") & (rob_ref.corruption != "clean")]
    in_rows, tr_rows, rob_rows, probe_rows = [], [], [], []
    for name in args.models:
        for ds in DATASETS:
            probe = fit_probe(name, ds)
            k = len(probe["class_to_idx"])
            proba = probe["proba"]
            Xte, yte, _ = load_feat(name, f"{ds}__test")
            y = np.array([probe["class_to_idx"][c] for c in yte])
            pred = proba(Xte).argmax(1)
            lo, hi = bootstrap_ci(y, pred, k)
            in_rows.append({"model": name, "dataset": ds, "n_test": len(y), "macro_f1": _macro_f1(y, pred, k),
                            "ci_low": lo, "ci_high": hi, "accuracy": float(np.mean(pred == y))})
            probe_rows.append({"model": name, "dataset": ds, "C": probe["C"], "val_macro_f1": probe["val_macro_f1"]})
            # transfer: other study datasets (test split) and external sets
            src_tv = pd.concat([study_rows(ds, "train"), study_rows(ds, "val")])
            src_map = taxonomy[ds]
            for target in [d for d in DATASETS if d != ds] + EXTERNALS:
                kind = "internal" if target in DATASETS else "external"
                key = f"{target}__test" if kind == "internal" else f"{target}__all"
                Xt, yt, sid = load_feat(name, key)
                rows = pd.DataFrame({"sample_id": sid, "label": yt})
                rows = rows.merge((study_rows(target, "test") if kind == "internal" else external_rows(target))
                                  [["sample_id", "sha256", "dhash64"]], on="sample_id")
                shared = sorted({c for c in src_map.values() if c} & {c for c in taxonomy[target].values() if c})
                rows["canon"] = rows["label"].map(lambda l: taxonomy[target].get(normalize_name(l)))
                rows = rows[rows["canon"].isin(shared)]
                rows, excluded = _decontaminate(rows, src_tv, TAU)
                if rows.empty:
                    continue
                keep = np.searchsorted(sid, rows["sample_id"].to_numpy())
                p_t = _restrict(proba(Xt[keep]), probe["class_to_idx"], src_map, shared)
                y_t = rows["canon"].map(shared.index).to_numpy()
                # in-domain reference on the same shared classes
                own = pd.DataFrame({"label": yte})
                own["canon"] = own["label"].map(lambda l: src_map.get(normalize_name(l)))
                mask = own["canon"].isin(shared).to_numpy()
                p_s = _restrict(proba(Xte[mask]), probe["class_to_idx"], src_map, shared)
                y_s = own.loc[mask, "canon"].map(shared.index).to_numpy()
                in_same, tgt = _macro_f1(y_s, p_s, len(shared)), _macro_f1(y_t, p_t, len(shared))
                tr_rows.append({"model": name, "source": ds, "target": target, "kind": kind, "shared_classes": len(shared),
                                "n_target": len(y_t), "n_excluded": len(excluded), "in_domain_same_classes": in_same,
                                "target_macro_f1": tgt, "transfer_gap": in_same - tgt})
            # corruptions
            zc = np.load(FEAT / f"{name}__{ds}__corrupted.npz", allow_pickle=True)
            for corruption in SEVERITY:
                for severity in range(1, 6):
                    pc = proba(zc[f"{corruption}|{severity}"]).argmax(1)
                    rob_rows.append({"model": name, "dataset": ds, "corruption": corruption, "severity": severity,
                                     "macro_f1": _macro_f1(y, pc, k)})
            print(f"{name} {ds}: in-domain {in_rows[-1]['macro_f1']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(in_rows).to_csv(OUT / "in_domain.csv", index=False)
    pd.DataFrame(probe_rows).to_csv(OUT / "probes.csv", index=False)
    pd.DataFrame(tr_rows).to_csv(OUT / "transfer.csv", index=False)
    rob = pd.DataFrame(rob_rows)
    rob.to_csv(OUT / "robustness_per_condition.csv", index=False)
    # summary per model and dataset: mean corrupted macro-F1, relative robustness, mCE vs ResNet-18
    summary = []
    for (name, ds), g in rob.groupby(["model", "dataset"]):
        clean = next(r["macro_f1"] for r in in_rows if r["model"] == name and r["dataset"] == ds)
        per_c = g.groupby("corruption").macro_f1
        ref = rob_ref[rob_ref.dataset == ds].groupby("corruption").macro_f1
        ce = [(1 - per_c.get_group(c)).sum() / (1 - ref.get_group(c)).sum() for c in SEVERITY]
        summary.append({"model": name, "dataset": ds, "clean_macro_f1": clean, "mean_corrupted_macro_f1": g.macro_f1.mean(),
                        "relative_robustness": g.macro_f1.mean() / clean, "mce": float(np.mean(ce))})
    pd.DataFrame(summary).to_csv(OUT / "robustness_summary.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    t = pd.DataFrame(tr_rows)
    if not t.empty:
        print(t.groupby(["model", "source"]).transfer_gap.agg(["min", "max"]).round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    f.add_argument("--limit", type=int, help="Smoke test: only the first N images of every set")
    f.add_argument("--device")
    e = sub.add_parser("evaluate")
    e.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    for p in (f, e):
        p.add_argument("--out", type=Path, help="Output folder (default audits/tau8/reference_models); use another for tests")
    args = parser.parse_args()
    if args.out:  # keep test features out of the real cache, which skips existing files
        global OUT, FEAT
        OUT, FEAT = args.out, args.out / "features"
    {"features": cmd_features, "evaluate": cmd_evaluate}[args.cmd](args)


if __name__ == "__main__":  # required on Windows (worker processes re-import this module)
    main()
