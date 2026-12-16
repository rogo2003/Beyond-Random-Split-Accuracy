"""Faithfulness-oriented Grad-CAM++ evaluation for the frozen test model.

Outputs include deletion/insertion AUC, confidence drop after masking the most
salient region, layer-randomization sanity correlations, and optional lesion-mask
localization metrics. Agreement with another explainer is not treated as proof
of explanation correctness.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import spearmanr, wilcoxon
from torch.utils.data import DataLoader

from config import DATA, FINAL, XAI
from data import eval_geometry_transform, load_test, unpack_batch
from model_factory import build_from_spec
from model_spec import ModelSpec


def spatial_convolutions(model: nn.Module, image: torch.Tensor) -> list:
    """Conv2d layers in execution order whose output still has a spatial map (H, W > 1).

    Some timm backbones (GhostNet, MobileNetV3) apply a 1x1 ``conv_head`` after
    global pooling; as a Grad-CAM target it yields a 1x1 map and therefore a
    blank heatmap, so such layers are excluded.
    """
    order, hooks = [], []
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            def hook(mod, _inputs, output, _order=order):
                if output.dim() == 4 and output.shape[-1] > 1 and output.shape[-2] > 1 and mod not in _order:
                    _order.append(mod)
            hooks.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(image)
    finally:
        for h in hooks:
            h.remove()
    return order


_POOLING = (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d, nn.AvgPool2d, nn.MaxPool2d, nn.Dropout)


def post_activation_feature_layer(model: nn.Module, image: torch.Tensor) -> nn.Module | None:
    """The module that outputs the final post-activation spatial feature map (the input to pooling).

    Among all modules except the model itself and pooling/dropout layers, it is the last one,
    in execution order, whose output is a spatial map and that runs exactly once per forward
    pass. Container hooks fire after their children, so this is the outermost module producing
    that map (e.g. ``layer4`` in ResNet, ``blocks`` in timm MobileNetV3, ``bn2`` in
    EfficientNet-Lite); modules reused within a block (torchvision ResNet's ReLU) are skipped.

    Targeting the last Conv2d instead reads activations before batch norm and a bounded
    activation (ReLU6, hard-swish), whose saturated regions have zero gradient: for
    MobileNetV3 and EfficientNet-Lite the resulting Grad-CAM++ maps were worse than random.
    """
    order, calls, hooks = [], {}, []
    for module in model.modules():
        if module is model or isinstance(module, _POOLING):
            continue
        def hook(mod, _inputs, output, _order=order, _calls=calls):
            _calls[mod] = _calls.get(mod, 0) + 1
            if isinstance(output, torch.Tensor) and output.dim() == 4 and output.shape[-1] > 1 and output.shape[-2] > 1:
                _order.append(mod)
        hooks.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(image)
    finally:
        for h in hooks:
            h.remove()
    for module in reversed(order):
        if calls.get(module) == 1:
            return module
    return None


def last_target_layer(model: nn.Module, image: torch.Tensor | None = None) -> nn.Module:
    """Grad-CAM++ target: the last post-activation spatial feature map (falls back to the last Conv2d)."""
    if image is not None:
        layer = post_activation_feature_layer(model, image)
        if layer is not None:
            return layer
        convs = spatial_convolutions(model, image)
        if convs:
            return convs[-1]
    convs = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    if convs:
        return convs[-1]
    norms = [module for module in model.modules() if isinstance(module, (nn.LayerNorm, nn.BatchNorm2d))]
    if norms:
        return norms[-1]
    raise ValueError("Model contains no Conv2d, LayerNorm, or BatchNorm layer for Grad-CAM++")


def gradcam_map(model, image: torch.Tensor, target_class: int) -> np.ndarray:
    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    with GradCAMPlusPlus(model=model, target_layers=[last_target_layer(model, image)]) as cam:
        result = cam(input_tensor=image, targets=[ClassifierOutputTarget(int(target_class))])
    return np.asarray(result[0], dtype=np.float32)


def class_probability(model, image: torch.Tensor, target_class: int) -> float:
    with torch.inference_mode():
        return float(torch.softmax(model(image), dim=1)[0, int(target_class)].cpu())


def _masked_class_probability(model, image, baseline, order, height, width, fraction, target_class, insert: bool) -> float:
    k = int(round(fraction * len(order)))
    selected = order[:k]
    mask = torch.zeros(height * width, dtype=torch.bool, device=image.device)
    if k:
        mask[torch.as_tensor(selected, device=image.device)] = True
    mask = mask.reshape(1, 1, height, width)
    # insert=True: masked (top-salient) pixels show real content, rest stays blurred.
    # insert=False (deletion): masked pixels are blurred out, rest stays real.
    composited = torch.where(mask, image, baseline) if insert else torch.where(mask, baseline, image)
    return class_probability(model, composited, target_class)


def deletion_insertion_auc(
    model, image: torch.Tensor, heatmap: np.ndarray, target_class: int, deletion_steps: int, insertion_steps: int
):
    import torchvision.transforms.functional as TF

    _, _, height, width = image.shape
    # `[::-1]` reverses into a negative-stride view; torch.as_tensor (called
    # per-slice in _masked_class_probability) rejects negative strides, so
    # force a contiguous, positive-stride array once here.
    order = np.ascontiguousarray(np.argsort(heatmap.reshape(-1))[::-1])
    # Gaussian blur infill eliminates out-of-distribution (OOD) edge artifacts
    baseline = TF.gaussian_blur(image, kernel_size=[21, 21], sigma=[10.0, 10.0])

    deletion_fractions = np.linspace(0.0, 1.0, deletion_steps + 1)
    deletion_scores = [
        _masked_class_probability(model, image, baseline, order, height, width, fraction, target_class, insert=False)
        for fraction in deletion_fractions
    ]
    insertion_fractions = np.linspace(0.0, 1.0, insertion_steps + 1)
    insertion_scores = [
        _masked_class_probability(model, image, baseline, order, height, width, fraction, target_class, insert=True)
        for fraction in insertion_fractions
    ]
    return {
        "deletion_auc": float(np.trapezoid(deletion_scores, deletion_fractions)),
        "insertion_auc": float(np.trapezoid(insertion_scores, insertion_fractions)),
        "deletion_fractions": deletion_fractions.tolist(),
        "insertion_fractions": insertion_fractions.tolist(),
        "deletion_scores": deletion_scores,
        "insertion_scores": insertion_scores,
    }


def confidence_drop(model, image, heatmap, target_class, top_fraction=0.2) -> float:
    threshold = np.quantile(heatmap, 1.0 - top_fraction)
    mask = torch.from_numpy((heatmap >= threshold)[None, None]).to(image.device)
    original = class_probability(model, image, target_class)
    occluded = class_probability(model, torch.where(mask, torch.zeros_like(image), image), target_class)
    return float(original - occluded)


def randomization_sanity(model, image, target_class, reference_map, max_layers: int):
    """Cascading model-parameter randomization (Adebayo et al., 2018), from the top down.

    Step 0 re-initializes the classifier (the last nn.Linear); steps 1..max_layers additionally
    re-initialize the last 1..max_layers spatial convolutions, cumulatively. After each step the
    Grad-CAM++ map is recomputed and compared with the original by Spearman rank correlation;
    a map that depends on the learned parameters should decorrelate. A randomized map that is
    constant (all zero, e.g. after a ReLU) has an undefined correlation and is recorded as 0,
    since it shares no structure with the original map.
    """
    randomized = copy.deepcopy(model)
    convolutions = spatial_convolutions(randomized, image)
    linears = [m for m in randomized.modules() if isinstance(m, nn.Linear)]
    steps = ([("classifier", linears[-1])] if linears else []) + [
        (f"classifier+{k}_conv", convolutions[-k]) for k in range(1, min(max_layers, len(convolutions)) + 1)]
    records = []
    for n_layers, (label, module) in enumerate(steps):
        module.reset_parameters()
        randomized_map = gradcam_map(randomized, image, target_class)
        if np.ptp(randomized_map) == 0:
            correlation = 0.0
        else:
            correlation = spearmanr(reference_map.ravel(), randomized_map.ravel()).statistic
        records.append({
            "randomized": label,
            "randomized_last_conv_layers": n_layers,  # convolutions re-initialized besides the classifier
            "spearman": float(correlation) if np.isfinite(correlation) else None,
        })
    return records


def load_mask_mapping(path: Path | None) -> dict:
    if path is None:
        return {}
    frame = pd.read_csv(path)
    if not {"sample_id", "mask_path"}.issubset(frame.columns):
        raise ValueError("Mask manifest must contain sample_id and mask_path")
    return dict(zip(frame["sample_id"].astype(str), frame["mask_path"].astype(str)))


def localization_metrics(heatmap: np.ndarray, mask_path: str, resolution: int, top_fraction=0.2) -> dict:
    from torchvision.transforms import InterpolationMode

    # Must match the exact geometry (resize ratio + center crop) applied to
    # the eval-time image the heatmap was computed from, or the mask and the
    # heatmap disagree about which pixel corresponds to which real location.
    mask_transform = eval_geometry_transform(resolution, interpolation=InterpolationMode.NEAREST)
    with Image.open(mask_path) as image:
        mask = np.asarray(mask_transform(image.convert("L"))) > 0
    prediction = heatmap >= np.quantile(heatmap, 1.0 - top_fraction)
    intersection = np.logical_and(prediction, mask).sum()
    union = np.logical_or(prediction, mask).sum()
    maximum = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    return {
        "pointing_game": bool(mask[maximum]),
        "top_region_iou": float(intersection / union) if union else 0.0,
        "energy_inside_mask": float(heatmap[mask].sum() / max(heatmap.sum(), 1e-12)),
        "mask_area_fraction": float(mask.mean()),
    }


def save_overlay(image_tensor: torch.Tensor, heatmap: np.ndarray, output: Path) -> None:
    mean = torch.tensor(DATA.mean).view(3, 1, 1)
    std = torch.tensor(DATA.std).view(3, 1, 1)
    image = (image_tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    heat = np.clip(heatmap, 0, 1)
    overlay = image.copy()
    overlay[..., 0] = np.clip(0.55 * image[..., 0] + 0.45 * heat, 0, 1)
    overlay[..., 1:] *= (1.0 - 0.20 * heat[..., None])
    Image.fromarray((overlay * 255).astype(np.uint8)).save(output)


def select_indices(dataset, model, device, samples_per_class: int, seed: int):
    loader = DataLoader(dataset, batch_size=FINAL.batch_size, shuffle=False, num_workers=FINAL.num_workers)
    predictions, labels = [], []
    with torch.inference_mode():
        for batch in loader:
            x, y, _ = unpack_batch(batch)
            predictions.extend(model(x.to(device)).argmax(dim=1).cpu().tolist())
            labels.extend(y.tolist())
    rng = np.random.default_rng(seed)
    selected = []
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    for class_index in sorted(np.unique(labels)):
        class_indices = np.flatnonzero(labels == class_index)
        correct = class_indices[predictions[class_indices] == labels[class_indices]]
        incorrect = class_indices[predictions[class_indices] != labels[class_indices]]
        n_error = min(len(incorrect), max(1, samples_per_class // 3))
        n_correct = min(len(correct), samples_per_class - n_error)
        if n_correct:
            selected.extend(rng.choice(correct, n_correct, replace=False).tolist())
        if n_error:
            selected.extend(rng.choice(incorrect, n_error, replace=False).tolist())
        remaining = samples_per_class - n_correct - n_error
        pool = np.setdiff1d(class_indices, np.asarray(selected, dtype=int), assume_unique=False)
        if remaining > 0 and len(pool):
            selected.extend(rng.choice(pool, min(remaining, len(pool)), replace=False).tolist())
    return sorted(set(selected))


def select_same_images(dataset, samples_per_class: int, seed: int, only_ids=None):
    """Model-independent sample (by true class only), so every model is audited on the same images."""
    rng = np.random.default_rng(seed)
    rows = dataset.rows
    if only_ids is not None:
        rows = rows[rows["sample_id"].isin(only_ids)]
    picked = []
    for _, group in rows.groupby("label_idx"):
        picked.extend(rng.choice(group.index.to_numpy(), size=min(samples_per_class, len(group)), replace=False).tolist())
    return sorted(picked)


def run(selection: Path, manifest: Path, mask_manifest: Path | None, output_dir: Path, samples_per_class: int,
        checkpoint_path: Path | None = None, same_images: bool = False):
    # By default the locked selected model; --checkpoint audits another locked
    # checkpoint (e.g. a baseline) under the identical protocol.
    selection_record = json.loads(selection.read_text(encoding="utf-8"))
    checkpoint_file = checkpoint_path or selection_record["selected_checkpoint"]
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    spec = ModelSpec.from_dict(checkpoint["model_spec"])
    test_ds, class_to_idx = load_test(manifest, spec.resolution)
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_from_spec(spec, len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    masks = load_mask_mapping(mask_manifest)
    if same_images:
        # Restricted to images with a leaf mask when a mask manifest is given.
        selected = select_same_images(test_ds, samples_per_class, seed=2026, only_ids=set(masks) if masks else None)
    else:
        selected = select_indices(test_ds, model, device, samples_per_class, seed=2026)
    output_dir = output_dir / spec.model_id()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for index in selected:
        image, true_label, sample_id = test_ds[index]
        image_batch = image.unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(image_batch)
            predicted = int(logits.argmax(dim=1))
        targets = {"predicted": predicted, "true": int(true_label)}
        # predicted == true_label for most correctly-classified samples, in
        # which case both entries name the same target class -- compute once
        # and reuse rather than re-running the whole Grad-CAM/faithfulness/
        # randomization-sanity pipeline twice for identical inputs.
        computed_by_class = {}
        for target_name, target_class in targets.items():
            if target_class not in computed_by_class:
                heatmap = gradcam_map(model, image_batch, target_class)
                faithfulness = deletion_insertion_auc(
                    model, image_batch, heatmap, target_class, XAI.deletion_steps, XAI.insertion_steps
                )
                # Random-saliency baseline: the same deletion/insertion curves with
                # pixels ranked at random, seeded by the image, so that Grad-CAM++
                # faithfulness can be judged against chance.
                seed = int(hashlib.sha256(f"{sample_id}|{target_class}".encode()).hexdigest()[:8], 16)
                random_map = np.random.default_rng(seed).random(heatmap.shape).astype(np.float32)
                random_faithfulness = deletion_insertion_auc(
                    model, image_batch, random_map, target_class, XAI.deletion_steps, XAI.insertion_steps
                )
                computed_by_class[target_class] = {
                    "heatmap": heatmap,
                    "faithfulness": faithfulness,
                    "random_faithfulness": random_faithfulness,
                    "confidence_drop": confidence_drop(model, image_batch, heatmap, target_class),
                    "randomization_sanity": randomization_sanity(
                        model, image_batch, target_class, heatmap, XAI.randomization_layers
                    ),
                }
            cached = computed_by_class[target_class]
            heatmap, faithfulness = cached["heatmap"], cached["faithfulness"]
            record = {
                "sample_id": sample_id, "true_class": class_names[true_label],
                "predicted_class": class_names[predicted], "correct": predicted == true_label,
                "target_type": target_name, "target_class": class_names[target_class],
                "deletion_auc": faithfulness["deletion_auc"],
                "insertion_auc": faithfulness["insertion_auc"],
                "deletion_auc_random": cached["random_faithfulness"]["deletion_auc"],
                "insertion_auc_random": cached["random_faithfulness"]["insertion_auc"],
                "confidence_drop_top20": cached["confidence_drop"],
                "randomization_sanity": cached["randomization_sanity"],
            }
            if sample_id in masks:
                location = localization_metrics(heatmap, masks[sample_id], spec.resolution)
                record["localization"] = location
                record.update({f"mask_{k}": v for k, v in location.items()})
                # >1 means Grad-CAM energy is concentrated on the masked region
                # more than a uniform map would be.
                record["mask_focus_ratio"] = location["energy_inside_mask"] / max(location["mask_area_fraction"], 1e-12)
            records.append(record)
            np.savez_compressed(output_dir / f"{sample_id.replace(':', '_')}_{target_name}.npz",
                                heatmap=heatmap, **faithfulness)
            save_overlay(image, heatmap, output_dir / f"{sample_id.replace(':', '_')}_{target_name}.png")

    frame = pd.DataFrame([{k: v for k, v in row.items() if k not in {"randomization_sanity", "localization"}} for row in records])
    frame.to_csv(output_dir / "xai_summary.csv", index=False)
    (output_dir / "xai_details.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    numeric = ["deletion_auc", "insertion_auc", "deletion_auc_random", "insertion_auc_random", "confidence_drop_top20"]
    numeric += [c for c in ("mask_energy_inside_mask", "mask_focus_ratio", "mask_pointing_game") if c in frame]
    aggregate = frame.groupby(["target_type", "correct"])[numeric].agg(["mean", "std", "median", "count"])
    aggregate.to_csv(output_dir / "xai_aggregate.csv")
    # Grad-CAM++ versus random saliency on the same images (predicted-class maps,
    # one per image): deletion AUC should be lower, insertion AUC higher.
    predicted = frame[frame["target_type"] == "predicted"]
    comparison = {"n_images": int(len(predicted))}
    for metric, alternative in (("deletion_auc", "less"), ("insertion_auc", "greater")):
        diff = predicted[metric] - predicted[f"{metric}_random"]
        test = wilcoxon(predicted[metric], predicted[f"{metric}_random"], alternative=alternative) if len(predicted) >= 6 else None
        comparison[metric] = {"median_gradcam": float(predicted[metric].median()),
                              "median_random": float(predicted[f"{metric}_random"].median()),
                              "median_difference": float(diff.median()),
                              "wilcoxon_one_sided_p": float(test.pvalue) if test else None}
    (output_dir / "xai_vs_random.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--mask-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=XAI.output_dir)
    parser.add_argument("--samples-per-class", type=int, default=XAI.samples_per_class)
    parser.add_argument("--checkpoint", type=Path, help="Audit this locked checkpoint instead of the selected one")
    parser.add_argument("--same-images", action="store_true",
                        help="Sample images by true class only, so all audited models see the same images")
    args = parser.parse_args()
    run(args.selection, args.manifest, args.mask_manifest, args.output_dir, args.samples_per_class,
        args.checkpoint, args.same_images)


if __name__ == "__main__":
    main()
