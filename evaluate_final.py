"""Locked test evaluation after validation-only model selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from calibration import fit_temperature, temperature_scale_logits
from config import FINAL
from data import load_test, manifest_content_hash_from_path, sha256_file, unpack_batch
from metrics import classification_metrics, ensure_probabilities
from model_factory import build_from_spec
from model_spec import ModelSpec
from run_context import write as write_run_context


def collect_logits(model, loader, device):
    logits, labels, sample_ids = [], [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            x, y, ids = unpack_batch(batch)
            logits.append(model(x.to(device)).cpu().numpy())
            labels.append(y.numpy())
            sample_ids.extend(list(ids))
    return np.concatenate(logits), np.concatenate(labels), np.asarray(sample_ids)


def bootstrap_metric_cis(
    y_true, logits, class_names, n_bootstrap=5000, seed=2026, compute_stratified=True
) -> dict:
    """Percentile bootstrap CIs for bounded publication metrics.

    The primary interval is the i.i.d. percentile bootstrap; when
    `compute_stratified` is True a secondary class-stratified percentile
    interval is added (doubling the cost). BCa intervals were removed: with
    discrete metrics near their ceiling the bias correction is dominated by
    ties and is unstable, and the manuscript reports percentile intervals.
    """
    y_true = np.asarray(y_true)
    logits = np.asarray(logits)
    rng = np.random.default_rng(seed)
    names = ("accuracy", "balanced_accuracy", "macro_f1", "nll", "brier", "ece")
    iid = {name: [] for name in names}
    stratified = {name: [] for name in names}
    n = len(y_true)
    class_indices = [np.flatnonzero(y_true == label) for label in np.unique(y_true)]

    for _ in range(n_bootstrap):
        idx_iid = rng.integers(0, n, n)
        m_iid = classification_metrics(y_true[idx_iid], logits[idx_iid], class_names, FINAL.ece_bins)
        for name in names:
            iid[name].append(m_iid[name])
        if compute_stratified:
            idx_strat = np.concatenate([
                rng.choice(indices, size=len(indices), replace=True) for indices in class_indices
            ])
            m_strat = classification_metrics(y_true[idx_strat], logits[idx_strat], class_names, FINAL.ece_bins)
            for name in names:
                stratified[name].append(m_strat[name])

    results = {}
    for name in names:
        arr = np.asarray(iid[name])
        results[name] = {
            "lower": float(np.quantile(arr, 0.025)),
            "upper": float(np.quantile(arr, 0.975)),
            "method": "iid_percentile_and_stratified" if compute_stratified else "iid_percentile",
            "bootstrap": int(n_bootstrap),
        }
        if compute_stratified:
            results[name]["lower_stratified"] = float(np.quantile(stratified[name], 0.025))
            results[name]["upper_stratified"] = float(np.quantile(stratified[name], 0.975))
    return results


def _validation_npz(checkpoint: Path, explicit: Path | None = None) -> Path:
    if explicit:
        return Path(explicit)
    stem = checkpoint.stem
    candidate = checkpoint.parent / f"{stem}_validation.npz"
    if not candidate.exists():
        raise FileNotFoundError(f"Validation logits not found: {candidate}")
    return candidate


def evaluate_checkpoint(
    checkpoint_path: Path,
    manifest_path: Path,
    output_root: Path = FINAL.evaluation_dir,
    validation_predictions: Path | None = None,
    selection_path: Path | None = None,
    n_bootstrap: int = FINAL.n_bootstrap,
) -> dict:
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    # Prefer the path-independent content hash so training on one machine
    # (e.g. Kaggle) and test-evaluating on another does not spuriously fail
    # merely because absolute image paths differ. Fall back to the legacy file
    # hash for checkpoints produced before this field existed.
    actual_manifest_file_hash = sha256_file(Path(manifest_path))
    actual_manifest_content_hash = manifest_content_hash_from_path(Path(manifest_path))
    expected_content_hash = checkpoint.get("manifest_content_sha256")
    if expected_content_hash:
        if expected_content_hash != actual_manifest_content_hash:
            raise ValueError(
                "Checkpoint was trained with a different manifest "
                "(content hash mismatch); refusing test evaluation"
            )
    else:
        expected_manifest_hash = checkpoint.get("manifest_sha256")
        if expected_manifest_hash and expected_manifest_hash != actual_manifest_file_hash:
            raise ValueError("Checkpoint was trained with a different manifest; refusing test evaluation")

    spec = ModelSpec.from_dict(checkpoint["model_spec"])
    test_ds, class_to_idx = load_test(manifest_path, spec.resolution)
    if checkpoint["class_to_idx"] != class_to_idx:
        raise ValueError("Class mapping differs between checkpoint and test manifest")
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    loader = DataLoader(
        test_ds, batch_size=FINAL.batch_size, shuffle=False,
        num_workers=FINAL.num_workers, pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_from_spec(spec, len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    test_logits, y_true, sample_ids = collect_logits(model, loader, device)

    val_path = _validation_npz(checkpoint_path, validation_predictions)
    val = np.load(val_path, allow_pickle=False)
    temperature = fit_temperature(val["logits"], val["y_true"])
    calibrated_test_logits = temperature_scale_logits(test_logits, temperature)
    raw_metrics = classification_metrics(y_true, test_logits, class_names, FINAL.ece_bins)
    calibrated_metrics = classification_metrics(y_true, calibrated_test_logits, class_names, FINAL.ece_bins)
    raw_cis = bootstrap_metric_cis(y_true, test_logits, class_names, n_bootstrap)
    calibrated_cis = bootstrap_metric_cis(y_true, calibrated_test_logits, class_names, n_bootstrap, seed=2027)

    out_dir = Path(output_root) / spec.model_id() / f"seed_{checkpoint['seed']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "test_predictions.npz"
    np.savez_compressed(
        pred_path, y_true=y_true, logits=test_logits,
        calibrated_logits=calibrated_test_logits,
        probabilities=ensure_probabilities(test_logits),
        calibrated_probabilities=ensure_probabilities(calibrated_test_logits),
        sample_ids=sample_ids, class_names=np.asarray(class_names),
    )
    result = {
        "model_id": spec.model_id(), "model_spec": spec.to_dict(),
        "role": spec.role, "seed": int(checkpoint["seed"]),
        "checkpoint": str(checkpoint_path), "manifest": str(manifest_path),
        "manifest_sha256": actual_manifest_file_hash,
        "manifest_content_sha256": actual_manifest_content_hash,
        "selection_path": str(selection_path) if selection_path else None,
        "temperature": temperature,
        "raw_metrics": raw_metrics, "raw_confidence_intervals": raw_cis,
        "calibrated_metrics": calibrated_metrics,
        "calibrated_confidence_intervals": calibrated_cis,
        "predictions": str(pred_path),
    }
    result_path = out_dir / "test_metrics.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_run_context(out_dir / "run_context.json", {
        "checkpoint": str(checkpoint_path), "manifest": str(manifest_path),
        "selection": str(selection_path) if selection_path else None,
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selection", type=Path)
    group.add_argument("--checkpoint", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--validation-predictions", type=Path)
    parser.add_argument("--output-root", type=Path, default=FINAL.evaluation_dir)
    parser.add_argument("--n-bootstrap", type=int, default=FINAL.n_bootstrap)
    args = parser.parse_args()

    if args.selection:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        checkpoint = Path(selection["selected_checkpoint"])
        validation = Path(selection["selected_validation_predictions"])
    else:
        checkpoint = args.checkpoint
        validation = args.validation_predictions
    result = evaluate_checkpoint(
        checkpoint, args.manifest, args.output_root, validation,
        args.selection, args.n_bootstrap,
    )
    print(json.dumps({
        "model_id": result["model_id"],
        "raw_macro_f1": result["raw_metrics"]["macro_f1"],
        "calibrated_macro_f1": result["calibrated_metrics"]["macro_f1"],
        "temperature": result["temperature"],
    }, indent=2))


if __name__ == "__main__":
    main()
