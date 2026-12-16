"""Sanity checks for Grad-CAM++ saliency maps, following Adebayo et al. (2018), "Sanity checks for saliency maps".

Two tests, as defined there:

``model``  Model-parameter randomization. All leaf modules with learnable parameters are listed in
           reverse execution order (the classifier first). Two variants:
           * cascading: re-initialize the top 1..n modules cumulatively;
           * independent: re-initialize only the n-th module, all others trained.
           Maps are compared with the trained model's map at fixed depths: the top module, then
           5, 10, 25, 50, 75 and 100 % of the modules, so networks of different depth are comparable.
``data``   Data randomization. The same architecture, from the same initialization and with the
           same optimizer, is trained on training labels permuted at random (seeded) until it fits
           them (training accuracy >= 95 %, as in the original test), without early stopping and
           without augmentation so that memorization is reachable. Its maps are compared with those
           of the model trained on the true labels, each for its own predicted class.

Similarity (both maps scaled to [0, 1]): Spearman rank correlation, Spearman of absolute values
(identical to the former for Grad-CAM++, whose maps are non-negative, but reported as in the
original), SSIM, and Pearson correlation of HOG features. A constant map shares no structure with
another and gets similarity 0 for the correlation measures. Maps that depend on what the model
learned should become dissimilar in both tests.

All models see the same images: ``--images-per-class`` per class from the test split (seed 2026).
Writes audits/tau8/sanity/<dataset>/ (model_randomization.csv, data_randomization.csv,
data_randomization_training.json, random_label_<model>_<init>.pt, summary.json; "_scratch" suffix for --init
scratch). ``--test lesion`` then runs the lesion-localization control on the saved random-label models
(lesion_control_records.csv, lesion_control_summary.csv).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load_splits, load_test  # noqa: E402
from export_edge import load_checkpoint  # noqa: E402
from xai import gradcam_map, select_same_images  # noqa: E402

FRACTIONS = (0.05, 0.10, 0.25, 0.50, 0.75, 1.00)


def similarity(reference: np.ndarray, other: np.ndarray) -> dict:
    from scipy.stats import pearsonr, spearmanr
    from skimage.feature import hog
    from skimage.metrics import structural_similarity

    def corr(fn, a, b):
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return 0.0
        value = fn(a, b).statistic
        return float(value) if np.isfinite(value) else 0.0

    a, b = (np.nan_to_num(m.astype(np.float64)) for m in (reference, other))
    hog_kw = dict(orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    return {"spearman": corr(spearmanr, a.ravel(), b.ravel()),
            "spearman_abs": corr(spearmanr, np.abs(a).ravel(), np.abs(b).ravel()),
            "ssim": float(np.nan_to_num(structural_similarity(a, b, data_range=1.0))),
            "hog": corr(pearsonr, hog(a, **hog_kw), hog(b, **hog_kw))}


def parameter_modules_top_down(model: nn.Module, image: torch.Tensor) -> list:
    """Leaf modules with their own learnable parameters, in reverse execution order."""
    order, hooks = [], []
    for name, module in model.named_modules():
        if list(module.children()) or not list(module.parameters(recurse=False)):
            continue
        def hook(mod, _inputs, _output, _name=name):
            if _name not in order:
                order.append(_name)
        hooks.append(module.register_forward_hook(hook))
    with torch.no_grad():
        model(image)
    for h in hooks:
        h.remove()
    return order[::-1]


def reinitialize(module: nn.Module) -> None:
    if hasattr(module, "reset_parameters"):
        module.reset_parameters()  # BatchNorm: also resets the running statistics
    else:
        for p in module.parameters(recurse=False):
            nn.init.normal_(p, std=0.02)


def model_randomization(model, name, images, device) -> list:
    rows = []
    order = parameter_modules_top_down(model, images[0][1].unsqueeze(0).to(device))
    counts = sorted({1, *[max(1, round(fr * len(order))) for fr in FRACTIONS]})
    for sample_id, image in images:
        x = image.unsqueeze(0).to(device)
        with torch.no_grad():
            cls = int(model(x).argmax(1))
        reference = gradcam_map(model, x, cls)
        cascade = copy.deepcopy(model)
        cascade_modules = dict(cascade.named_modules())
        done = 0
        for n in counts:
            for k in range(done, n):
                reinitialize(cascade_modules[order[k]])
            done = n
            rows.append({"model": name, "sample_id": sample_id, "mode": "cascading", "n_randomized": n,
                         "fraction": n / len(order), "deepest": order[n - 1], **similarity(reference, gradcam_map(cascade, x, cls))})
            independent = copy.deepcopy(model)
            reinitialize(dict(independent.named_modules())[order[n - 1]])
            rows.append({"model": name, "sample_id": sample_id, "mode": "independent", "n_randomized": n,
                         "fraction": n / len(order), "deepest": order[n - 1], **similarity(reference, gradcam_map(independent, x, cls))})
            del independent
        del cascade
    return rows


def train_random_labels(checkpoint_path: Path, manifest: Path, device, seed: int, max_epochs: int, target_acc: float,
                        pretrained: bool = True):
    """Same architecture and initialization as the trained model, fitted to permuted training labels."""
    from model_factory import build_from_spec
    from model_spec import ModelSpec
    from config import FINAL

    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    spec = ModelSpec.from_dict(ck["model_spec"])
    torch.manual_seed(seed)
    model = build_from_spec(spec, len(ck["class_to_idx"]), pretrained=pretrained).to(device)
    train_ds, _, _, _ = load_splits(manifest, spec.resolution)
    train_ds.transform = load_test(manifest, spec.resolution)[0].transform  # no augmentation
    labels = np.array([int(train_ds[i][1]) for i in range(len(train_ds))])
    permuted = np.random.default_rng(seed).permutation(labels)
    xs = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
    ys = torch.from_numpy(permuted).long()
    opt = torch.optim.AdamW(model.parameters(), lr=FINAL.lr, weight_decay=FINAL.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        idx = torch.randperm(len(xs), generator=torch.Generator().manual_seed(seed + epoch))
        for s in range(0, len(xs), FINAL.batch_size):
            b = idx[s:s + FINAL.batch_size]
            opt.zero_grad()
            loss_fn(model(xs[b].to(device)), ys[b].to(device)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(xs[s:s + 64].to(device)).argmax(1).cpu() for s in range(0, len(xs), 64)])
        acc = float((pred == ys).float().mean())
        history.append({"epoch": epoch, "train_accuracy_on_permuted_labels": acc})
        if acc >= target_acc:
            break
    return model.eval(), {"epochs": len(history), "final_train_accuracy": history[-1]["train_accuracy_on_permuted_labels"],
                          "reached_target": history[-1]["train_accuracy_on_permuted_labels"] >= target_acc,
                          "target": target_acc, "n_train": int(len(xs)), "history": history}


def lesion_control(dataset: str, names: list, checkpoints: dict, out: Path, device) -> None:
    """Lesion localization of the random-label models on the expert boxes of TeaLeafDiseaseBD.

    Same images, masks, target (true class) and metrics as tools/lesion_localization.py for the
    trained models; the per-image records of that run are the paired reference. If the trained
    model points at lesions more often than its random-label twin, the maps carry information that
    depends on the label--image relationship, beyond merely responding to the leaf.
    """
    from scipy.stats import binomtest, wilcoxon
    from data import build_transforms, normalize_name, open_image
    from external_test import load_taxonomy
    from xai import localization_metrics

    lesion_dir = Path("audits/tau8/lesion_localization")
    ref = pd.read_csv(lesion_dir / "lesion_localization_records.csv")
    ref = ref[(ref.source == dataset) & (ref.target_type == "true")]
    paths = pd.read_csv(Path("data/external_manifests/tealeafdiseasebd.csv"), usecols=["sample_id", "path"])
    taxonomy = load_taxonomy()
    rows, summary = [], []
    for name in names:
        trained = ref[ref.is_selected] if name == "selected" else ref[ref.model_id.str.startswith(f"baseline__{name}_r")]
        trained = trained.merge(paths, on="sample_id")
        for ckpt in sorted(out.glob(f"random_label_{name}_*.pt")):
            init = ckpt.stem.rsplit("_", 1)[1]
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            from model_factory import build_from_spec
            from model_spec import ModelSpec
            spec = ModelSpec.from_dict(ck["model_spec"])
            model = build_from_spec(spec, len(ck["class_to_idx"]), pretrained=False)
            model.load_state_dict(ck["state_dict"])
            model.to(device).eval()
            canon_to_local = {taxonomy[dataset].get(normalize_name(c)): i for c, i in ck["class_to_idx"].items()}
            transform = build_transforms(spec.resolution, train=False)
            for r in trained.itertuples():
                with open_image(r.path) as image:
                    x = transform(image.convert("RGB")).unsqueeze(0).to(device)
                mask = lesion_dir / "masks" / f"{r.sample_id.replace(':', '_')}.png"
                loc = localization_metrics(gradcam_map(model, x, canon_to_local[r.true_class]), str(mask), spec.resolution)
                rows.append({"model": name, "init": init, "sample_id": r.sample_id,
                             "pointing_trained": bool(r.pointing_game), "pointing_random_label": bool(loc["pointing_game"]),
                             "focus_trained": r.lesion_focus_ratio,
                             "focus_random_label": loc["energy_inside_mask"] / max(loc["mask_area_fraction"], 1e-12)})
            g = pd.DataFrame([x for x in rows if x["model"] == name and x["init"] == init])
            better = int((g.pointing_trained & ~g.pointing_random_label).sum())
            worse = int((~g.pointing_trained & g.pointing_random_label).sum())
            summary.append({"model": name, "init": init, "n_images": len(g),
                            "pointing_trained": g.pointing_trained.mean(), "pointing_random_label": g.pointing_random_label.mean(),
                            "discordant_trained_only": better, "discordant_random_only": worse,
                            # exact McNemar: one-sided, trained model hits more often
                            "mcnemar_one_sided_p": binomtest(better, better + worse, 0.5, alternative="greater").pvalue if better + worse else 1.0,
                            "median_focus_trained": g.focus_trained.median(), "median_focus_random_label": g.focus_random_label.median(),
                            "wilcoxon_focus_one_sided_p": wilcoxon(g.focus_trained, g.focus_random_label, alternative="greater").pvalue,
                            "pointing_chance": float(ref.lesion_area_fraction.mean())})
            print(f"lesion control: {name} ({init}) done ({len(g)} images)", flush=True)
    pd.DataFrame(rows).to_csv(out / "lesion_control_records.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(out / "lesion_control_summary.csv", index=False)
    print(s.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--test", choices=["model", "data", "both", "lesion"], default="both")
    parser.add_argument("--images-per-class", type=int, default=5)
    parser.add_argument("--data-models", nargs="+", default=["selected", "resnet18"],
                        help="Models retrained on permuted labels: 'selected' and/or baseline backbone names")
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--init", choices=["imagenet", "scratch"], default="imagenet",
                        help="Initialization of the random-label model: ImageNet weights (as the trained models) or random (as in the original test)")
    parser.add_argument("--target-accuracy", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("audits/tau8/sanity"))
    args = parser.parse_args()

    root = Path("runs") / args.dataset
    manifest = Path("data/manifests") / f"{args.dataset}.csv"
    out = args.output_dir / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selection = json.loads((root / "selection" / "selection.json").read_text())
    checkpoints = {"selected": Path(selection["selected_checkpoint"])}
    for f in sorted(glob.glob(str(root / "test_evaluation" / "baseline__*" / "seed_*" / "test_metrics.json"))):
        backbone = re.sub(r"_r\d+_d[\d.]+$", "", Path(f).parent.parent.name.replace("baseline__", ""))
        checkpoints[backbone] = Path(json.loads(Path(f).read_text())["checkpoint"])

    suffix = "" if args.init == "imagenet" else f"_{args.init}"
    if args.test == "lesion":
        lesion_control(args.dataset, args.data_models, checkpoints, out, device)
        return
    summary = {"dataset": args.dataset, "init": args.init, "images_per_class": args.images_per_class, "seed": args.seed}
    if args.test in ("model", "both"):
        rows = []
        for name, ck in checkpoints.items():
            model, spec, _ = load_checkpoint(ck)
            model.to(device).eval()
            test_ds, _ = load_test(manifest, spec.resolution)
            idx = select_same_images(test_ds, args.images_per_class, seed=args.seed)
            images = [(test_ds[i][2], test_ds[i][0]) for i in idx]
            rows += model_randomization(model, name, images, device)
            print(f"model randomization: {name} done ({len(images)} images)", flush=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(out / "model_randomization.csv", index=False)
        frame["depth"] = pd.cut(frame.fraction, [0, 0.03, 0.075, 0.175, 0.375, 0.625, 0.875, 1.0],
                                labels=["top", "5%", "10%", "25%", "50%", "75%", "100%"])
        summary["model_randomization_median"] = (
            frame.groupby(["mode", "model", "depth"], observed=True)[["spearman", "ssim", "hog"]].median().round(3)
            .reset_index().to_dict(orient="records"))
    if args.test in ("data", "both"):
        rows, training = [], {}
        for name in args.data_models:
            ck = checkpoints[name]
            true_model, spec, true_ck = load_checkpoint(ck)
            true_model.to(device).eval()
            random_model, info = train_random_labels(ck, manifest, device, args.seed, args.max_epochs, args.target_accuracy,
                                                        pretrained=args.init == "imagenet")
            training[name] = info
            # kept for the lesion-localization control (--test lesion)
            torch.save({"model_spec": true_ck["model_spec"], "class_to_idx": true_ck["class_to_idx"],
                        "state_dict": random_model.state_dict(), "init": args.init, "label_permutation_seed": args.seed,
                        "training": {k: info[k] for k in ("epochs", "final_train_accuracy", "reached_target")}},
                       out / f"random_label_{name}_{args.init}.pt")
            test_ds, _ = load_test(manifest, spec.resolution)
            for i in select_same_images(test_ds, args.images_per_class, seed=args.seed):
                image, _, sample_id = test_ds[i]
                x = image.unsqueeze(0).to(device)
                with torch.no_grad():
                    c_true, c_rand = int(true_model(x).argmax(1)), int(random_model(x).argmax(1))
                rows.append({"model": name, "sample_id": sample_id,
                             **similarity(gradcam_map(true_model, x, c_true), gradcam_map(random_model, x, c_rand))})
            print(f"data randomization: {name} trained {info['epochs']} epochs, permuted-label train acc "
                  f"{info['final_train_accuracy']:.3f}", flush=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(out / f"data_randomization{suffix}.csv", index=False)
        (out / f"data_randomization_training{suffix}.json").write_text(json.dumps(training, indent=2), encoding="utf-8")
        summary["data_randomization_median"] = frame.groupby("model")[["spearman", "ssim", "hog"]].median().round(3).reset_index().to_dict(orient="records")
        summary["data_randomization_training"] = {k: {kk: v[kk] for kk in ("epochs", "final_train_accuracy", "reached_target")} for k, v in training.items()}
    (out / ("summary.json" if args.test == "both" and not suffix else f"summary_{args.test}{suffix}.json")).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if "training" in k}, indent=2))


if __name__ == "__main__":
    main()
