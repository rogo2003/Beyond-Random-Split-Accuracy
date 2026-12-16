"""Full training on train/validation only.

This module never constructs the test dataset. It saves validation logits and
metrics for model/seed selection. Test evaluation is performed only by
``evaluate_final.py`` after ``select_model.py`` writes a frozen selection file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import FINAL
from data import (
    class_counts, load_manifest, load_train_val, make_loader_generator,
    manifest_content_hash, seed_worker, sha256_file, unpack_batch,
    verify_split_integrity,
)
from metrics import classification_metrics, metric_improved, worst_metric_value
from model_factory import build_from_spec, count_flops_millions, count_params_millions
from model_spec import ModelSpec
from run_context import write as write_run_context


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def collect_logits(model, loader, device):
    logits, labels, sample_ids = [], [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            x, y, ids = unpack_batch(batch)
            logits.append(model(x.to(device)).cpu().numpy())
            labels.append(y.numpy())
            sample_ids.extend(list(ids) if ids is not None else [""] * len(y))
    return np.concatenate(logits), np.concatenate(labels), np.asarray(sample_ids)


def train_one_seed(
    spec: ModelSpec, manifest_path: Path, seed: int,
    output_root: Path = FINAL.checkpoint_dir,
) -> dict:
    run_dir = Path(output_root) / spec.model_id()
    checkpoint = run_dir / f"seed_{seed}.pt"
    validation_predictions = run_dir / f"seed_{seed}_validation.npz"
    learning_curve = run_dir / f"seed_{seed}_learning_curve.csv"
    if (
        checkpoint.exists() and checkpoint.stat().st_size > 0
        and validation_predictions.exists() and validation_predictions.stat().st_size > 0
        and learning_curve.exists() and learning_curve.stat().st_size > 0
    ):
        print(f"[skip] Seed {seed} already trained for {spec.model_id()}; loading cached metrics.")
        ckpt = torch.load(checkpoint, map_location="cpu")
        npz = np.load(validation_predictions)
        val_metrics = classification_metrics(npz["y_true"], npz["logits"], list(npz["class_names"]), FINAL.ece_bins)
        model = build_from_spec(spec, len(npz["class_names"]), pretrained=False)
        return {
            "model_id": spec.model_id(),
            "configuration_id": spec.configuration_id(),
            "model_spec": spec.to_dict(),
            "seed": seed,
            "best_epoch": int(ckpt.get("best_epoch", 0)),
            "val_metrics": val_metrics,
            "params_m": count_params_millions(model),
            "flops_m": count_flops_millions(model, spec.resolution),
            "checkpoint_size_mb": checkpoint.stat().st_size / (1024 ** 2),
            "checkpoint": str(checkpoint),
            "validation_predictions": str(validation_predictions),
        }

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_manifest(manifest_path)
    verify_split_integrity(manifest)
    train_ds, val_ds, class_to_idx = load_train_val(manifest_path, spec.resolution, manifest=manifest)
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    num_classes = len(class_names)

    generator = make_loader_generator(seed)
    train_loader = DataLoader(
        train_ds, batch_size=FINAL.batch_size, shuffle=True,
        num_workers=FINAL.num_workers, worker_init_fn=seed_worker,
        generator=generator, pin_memory=device.type == "cuda",
        persistent_workers=FINAL.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=FINAL.batch_size, shuffle=False,
        num_workers=FINAL.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=FINAL.num_workers > 0,
    )

    model = build_from_spec(spec, num_classes, pretrained=True).to(device)
    counts = class_counts(manifest_path, "train", num_classes=num_classes, manifest=manifest)
    zero_count_classes = [class_names[i] for i, c in enumerate(counts) if c == 0]
    if zero_count_classes:
        raise ValueError(
            f"Class(es) {zero_count_classes} have zero training-split rows in the "
            f"manifest ({manifest_path}); cannot train on or weight a class with no "
            "training data. Check the manifest's split assignment."
        )
    weights = len(counts) / counts
    weights = weights / weights.mean()
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device) if FINAL.class_weighted_loss else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=FINAL.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=FINAL.lr, weight_decay=FINAL.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINAL.epochs)
    use_amp = FINAL.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_metric = worst_metric_value(FINAL.primary_metric)
    best_state = None
    best_epoch = -1
    history = []
    patience = 0
    for epoch in range(1, FINAL.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        n_batches = 0
        for batch in train_loader:
            x, y, _ = unpack_batch(batch)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach()
            n_batches += 1
        scheduler.step()

        val_logits, val_labels, _ = collect_logits(model, val_loader, device)
        val_metrics = classification_metrics(val_labels, val_logits, class_names, FINAL.ece_bins)
        score = float(val_metrics[FINAL.primary_metric])
        history.append({
            "epoch": epoch, "train_loss": float(loss_sum) / max(n_batches, 1),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            **{f"val_{k}": val_metrics[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "nll", "brier", "ece")},
        })
        if metric_improved(score, best_metric, FINAL.primary_metric):
            best_metric = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= FINAL.early_stop_patience:
                break

    if best_state is None:
        raise RuntimeError("Training completed without a valid checkpoint")
    model.load_state_dict(best_state)
    val_logits, val_labels, val_ids = collect_logits(model, val_loader, device)
    val_metrics = classification_metrics(val_labels, val_logits, class_names, FINAL.ece_bins)

    run_dir = Path(output_root) / spec.model_id()
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / f"seed_{seed}.pt"
    torch.save({
        "state_dict": best_state,
        "model_spec": spec.to_dict(),
        "class_to_idx": class_to_idx,
        "manifest_path": str(Path(manifest_path).resolve()),
        "manifest_sha256": sha256_file(Path(manifest_path)),
        "manifest_content_sha256": manifest_content_hash(manifest),
        "seed": seed,
        "best_epoch": best_epoch,
        "validation_metric": FINAL.primary_metric,
    }, checkpoint)
    validation_predictions = run_dir / f"seed_{seed}_validation.npz"
    np.savez_compressed(
        validation_predictions,
        y_true=val_labels,
        logits=val_logits,
        sample_ids=val_ids,
        class_names=np.asarray(class_names),
    )
    pd.DataFrame(history).to_csv(run_dir / f"seed_{seed}_learning_curve.csv", index=False)
    write_run_context(run_dir / f"seed_{seed}_run_context.json", {
        "manifest": str(manifest_path), "model_spec": spec.to_dict(), "seed": seed,
    })
    return {
        "model_id": spec.model_id(),
        "configuration_id": spec.configuration_id(),
        "model_spec": spec.to_dict(),
        "seed": seed,
        "best_epoch": best_epoch,
        "val_metrics": val_metrics,
        "params_m": count_params_millions(model),
        "flops_m": count_flops_millions(model, spec.resolution),
        "checkpoint_size_mb": checkpoint.stat().st_size / (1024 ** 2),
        "checkpoint": str(checkpoint),
        "validation_predictions": str(validation_predictions),
    }


def train_spec(
    spec: ModelSpec, manifest_path: Path, seeds: Iterable[int] = FINAL.seeds,
    output_root: Path = FINAL.checkpoint_dir,
) -> List[dict]:
    seeds = list(seeds)
    if not seeds:
        raise ValueError(
            "train_spec received an empty seed list; at least one seed is "
            "required (an empty --seeds flag silently overrides its default "
            "-- pass explicit seed values)."
        )
    results = []
    for seed in seeds:
        start = time.time()
        result = train_one_seed(spec, manifest_path, int(seed), output_root)
        result["train_seconds"] = float(time.time() - start)
        results.append(result)
        print(
            f"[{spec.model_id()} seed={seed}] val_macro_f1="
            f"{result['val_metrics']['macro_f1']:.4f} epoch={result['best_epoch']}"
        )
    out = Path(output_root) / spec.model_id() / "all_seeds.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _spec_from_args(args) -> ModelSpec:
    if args.from_csv and args.model_id:
        frame = pd.read_csv(args.from_csv)
        row = frame[frame["genotype_id"] == args.model_id]
        if row.empty:
            raise SystemExit(f"{args.model_id!r} not found in {args.from_csv}")
        row = row.iloc[0]
        return ModelSpec(str(row["backbone"]), int(row["resolution"]), float(row["dropout"]), args.role)
    if args.backbone and args.resolution is not None:
        return ModelSpec(args.backbone, args.resolution, args.dropout, args.role)
    raise SystemExit("Provide --from-csv with --model-id, or --backbone with --resolution.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--from-csv", type=Path)
    parser.add_argument("--model-id")
    parser.add_argument("--backbone")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--role", default="searched", choices=["searched", "baseline", "proxy_validation"])
    parser.add_argument("--seeds", nargs="*", type=int, default=list(FINAL.seeds))
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    train_spec(_spec_from_args(args), args.manifest, args.seeds, args.output_root)


if __name__ == "__main__":
    main()
