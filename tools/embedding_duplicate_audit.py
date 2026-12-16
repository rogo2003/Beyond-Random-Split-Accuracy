"""Second-stage, embedding-based duplicate audit (within- and cross-dataset).

The pipeline's decontamination uses a 256-bit difference hash, which is robust
to resizing and re-encoding but blind to crops, flips, colour edits, watermarks
and re-photographed prints. This tool adds the embedding check that current
dataset papers use as a second stage: every raw (non-augmented, included)
image is embedded once with a copy-detection or self-supervised backbone, and
for each evaluation protocol every target-test image is matched to its nearest
source train/val image by cosine similarity.

Protocols audited
-----------------
* ``within``: <dataset> train+val vs <dataset> test (all classes). This is the
  reference distribution: it contains the known sri_lankan burst duplicates.
* ``cross``: all six directed pairs, source train+val vs target test,
  restricted to the aligned classes of configs/taxonomy_map.json exactly as
  cross_dataset.py builds its manifests.

Backends
--------
* ``sscd`` (recommended for the manuscript): SSCD copy-detection descriptor,
  Pizzi et al., CVPR 2022. Download a TorchScript checkpoint (e.g.
  ``sscd_disc_mixup.torchscript.pt``) from
  https://github.com/facebookresearch/sscd-copy-detection and pass
  ``--sscd-checkpoint``. The SSCD authors suggest ~0.75 cosine as a starting
  threshold; calibrate it with the human review sheet rather than citing it.
* ``dinov2``: timm ``vit_small_patch14_dinov2.lvd142m`` CLS embedding (one-time
  Hugging Face download). No standard threshold exists; rely on the review.

Flagged target-test images are expanded to their whole manifest ``group_id``
so burst/near-duplicate groups are removed together, not image by image.

Outputs (default ``audits/embedding_duplicate_audit/<backend>/``; never writes
to runs/, data/manifests/ or config):
* ``embeddings_<dataset>.npz``   cached L2-normalised embeddings
* ``summary.csv``                per protocol: counts flagged at each threshold
* ``nearest_neighbours.csv``     every target-test image, its NN and similarity
* ``review_pairs.csv``           pairs to verify by eye (fill ``verdict``)
* ``review_sheet.html``          side-by-side thumbnails of review pairs
* ``similarity_histogram.png``   within vs cross NN-similarity distributions

Read-only with respect to pipeline state. Uses the CPU/GPU heavily while
embedding, so run it when no training job is active.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import load_manifest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
DEFAULT_THRESHOLDS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class _ImageList(Dataset):
    def __init__(self, paths: list[str], transform):
        self.paths, self.transform = paths, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def _build_backend(name: str, sscd_checkpoint: Path | None, device: torch.device):
    # Resize to a fixed square without cropping: a centre crop would discard
    # exactly the borders that distinguish a cropped copy from its original.
    if name == "sscd":
        if sscd_checkpoint is None or not sscd_checkpoint.exists():
            raise FileNotFoundError("--backend sscd needs --sscd-checkpoint pointing at a TorchScript file")
        model = torch.jit.load(str(sscd_checkpoint), map_location=device)
        size = 288
    elif name == "dinov2":
        import timm
        model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
        size = 224
    else:
        raise ValueError(f"Unknown backend {name!r}")
    transform = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return model.to(device).eval(), transform


@torch.no_grad()
def _embed(paths: list[str], model, transform, device, batch_size: int, num_workers: int) -> np.ndarray:
    loader = DataLoader(_ImageList(paths, transform), batch_size=batch_size, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    chunks = []
    for done, batch in enumerate(loader, start=1):
        features = model(batch.to(device)).float()
        chunks.append(torch.nn.functional.normalize(features, dim=1).cpu().numpy())
        if done % 20 == 0:
            print(f"    {min(done * batch_size, len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(chunks).astype(np.float32)


def _load_raw(dataset: str) -> pd.DataFrame:
    df = load_manifest(WORKSPACE_ROOT / "data" / "manifests" / f"{dataset}.csv", verify_paths=False)
    return df[df["include"] & ~df["is_augmented"]].reset_index(drop=True)


def _embeddings_for(dataset: str, df: pd.DataFrame, out_dir: Path, model, transform, args) -> np.ndarray:
    cache = out_dir / f"embeddings_{dataset}.npz"
    if cache.exists():
        stored = np.load(cache, allow_pickle=False)
        if stored["sample_id"].tolist() == df["sample_id"].tolist():
            print(f"  {dataset}: using cached embeddings")
            return stored["embedding"]
        print(f"  {dataset}: cache does not match manifest, re-embedding")
    print(f"  {dataset}: embedding {len(df)} images")
    emb = _embed(df["path"].tolist(), model, transform, args.device, args.batch_size, args.num_workers)
    np.savez_compressed(cache, sample_id=np.array(df["sample_id"].tolist()), embedding=emb)
    return emb


def _protocols() -> list[tuple[str, str, str]]:
    return [("within", d, d) for d in DATASETS] + [("cross", s, t) for s, t in permutations(DATASETS, 2)]


def _select(df: pd.DataFrame, emb: np.ndarray, splits: set[str], mapping: dict | None, common: set | None):
    mask = df["split"].isin(splits)
    if mapping is not None:
        mask &= df["label"].map(mapping).isin(common)
    mask = mask.to_numpy()
    return df[mask].reset_index(drop=True), emb[mask]


def _hamming(a, b) -> int:
    return (int(a) ^ int(b)).bit_count()


def _write_review_sheet(path: Path, rows: list[dict]) -> None:
    def img(p: str) -> str:
        return f'<img src="{html.escape(Path(p).as_uri())}" loading="lazy">'
    body = "\n".join(
        f"<tr><td>{r['review_id']}</td><td>{html.escape(r['protocol'])}<br>{r['reason']}<br>"
        f"cos={r['cosine']:.3f}<br>hash={r['hash_bits']}</td>"
        f"<td>{img(r['target_path'])}<br>{html.escape(r['target_label'])}</td>"
        f"<td>{img(r['source_path'])}<br>{html.escape(r['source_label'])}</td></tr>"
        for r in rows
    )
    path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Duplicate review</title>"
        "<style>body{font-family:sans-serif}td{vertical-align:top;padding:6px;border-bottom:1px solid #ccc}"
        "img{width:240px;height:240px;object-fit:contain;background:#eee}</style>"
        "<p>Record verdicts (duplicate / near_duplicate / distinct) in review_pairs.csv by review_id.</p>"
        f"<table><tr><th>id</th><th>pair</th><th>target test</th><th>nearest source</th></tr>{body}</table>",
        encoding="utf-8",
    )


def _plot(path: Path, nn: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 81)
    for kind, color in (("within", "#c0392b"), ("cross", "#2471a3")):
        values = nn.loc[nn["kind"] == kind, "cosine"]
        ax.hist(values, bins=bins, alpha=0.6, color=color, label=f"{kind}-dataset (n={len(values)})")
    ax.set_xlabel("Cosine similarity of target-test image to nearest source train/val image")
    ax.set_ylabel("Test images")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["sscd", "dinov2"], default="sscd")
    parser.add_argument("--sscd-checkpoint", type=Path)
    parser.add_argument("--taxonomy-map", type=Path, default=WORKSPACE_ROOT / "configs" / "taxonomy_map.json")
    parser.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--flag-threshold", type=float, default=0.75,
                        help="Similarity at which a test image counts as a candidate duplicate.")
    parser.add_argument("--calibration-band", type=float, default=0.10,
                        help="Also sample pairs this far below --flag-threshold for review.")
    parser.add_argument("--calibration-per-protocol", type=int, default=10)
    parser.add_argument("--max-review-per-protocol", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    args.device = torch.device(args.device)

    out_dir = args.output_dir or WORKSPACE_ROOT / "audits" / "embedding_duplicate_audit" / args.backend
    out_dir.mkdir(parents=True, exist_ok=True)
    taxonomy = json.loads(args.taxonomy_map.read_text(encoding="utf-8"))
    rng = np.random.default_rng(args.seed)

    model, transform = _build_backend(args.backend, args.sscd_checkpoint, args.device)
    frames = {d: _load_raw(d) for d in DATASETS}
    embeddings = {d: _embeddings_for(d, frames[d], out_dir, model, transform, args) for d in DATASETS}

    summary_rows, nn_rows, review_rows = [], [], []
    for kind, source, target in _protocols():
        protocol = f"{source}->{target}" if kind == "cross" else f"{source} (within)"
        if kind == "cross":
            common = ({v for v in taxonomy[source].values() if v} & {v for v in taxonomy[target].values() if v})
            src, src_emb = _select(frames[source], embeddings[source], {"train", "val"}, taxonomy[source], common)
            tgt, tgt_emb = _select(frames[target], embeddings[target], {"test"}, taxonomy[target], common)
        else:
            src, src_emb = _select(frames[source], embeddings[source], {"train", "val"}, None, None)
            tgt, tgt_emb = _select(frames[target], embeddings[target], {"test"}, None, None)

        sims = tgt_emb @ src_emb.T
        nn_idx = sims.argmax(axis=1)
        nn_sim = sims[np.arange(len(tgt)), nn_idx]

        # Expand flags to whole target groups so burst sequences leave together.
        flagged = nn_sim >= args.flag_threshold
        flagged_groups = set(tgt.loc[flagged, "group_id"])
        group_flagged = tgt["group_id"].isin(flagged_groups).to_numpy()

        row = {"kind": kind, "protocol": protocol, "n_source_trainval": len(src), "n_target_test": len(tgt),
               "max_cosine": round(float(nn_sim.max()), 4), "p99_cosine": round(float(np.percentile(nn_sim, 99)), 4),
               "median_cosine": round(float(np.median(nn_sim)), 4)}
        for threshold in args.thresholds:
            row[f"n_ge_{threshold:.2f}"] = int((nn_sim >= threshold).sum())
        row["n_flagged_at_flag_threshold"] = int(flagged.sum())
        row["n_excluded_after_group_expansion"] = int(group_flagged.sum())
        row["pct_test_excluded"] = round(100 * group_flagged.mean(), 2)
        summary_rows.append(row)

        for i in range(len(tgt)):
            s = src.iloc[nn_idx[i]]
            nn_rows.append({"kind": kind, "protocol": protocol, "target_sample_id": tgt.at[i, "sample_id"],
                            "target_label": tgt.at[i, "label"], "source_sample_id": s["sample_id"],
                            "source_label": s["label"], "source_split": s["split"], "cosine": float(nn_sim[i]),
                            "hash_bits": _hamming(tgt.at[i, "dhash64"], s["dhash64"]),
                            "flagged": bool(flagged[i]), "excluded_with_group": bool(group_flagged[i])})

        order = np.argsort(-nn_sim)
        picks = [(i, "above_threshold") for i in order if flagged[i]][: args.max_review_per_protocol]
        band = np.where((nn_sim < args.flag_threshold) & (nn_sim >= args.flag_threshold - args.calibration_band))[0]
        if len(band):
            chosen = rng.choice(band, size=min(args.calibration_per_protocol, len(band)), replace=False)
            picks += [(int(i), "calibration_band") for i in chosen]
        for i, reason in picks:
            s = src.iloc[nn_idx[i]]
            review_rows.append({"review_id": len(review_rows) + 1, "protocol": protocol, "reason": reason,
                                "cosine": float(nn_sim[i]), "hash_bits": _hamming(tgt.at[i, "dhash64"], s["dhash64"]),
                                "target_sample_id": tgt.at[i, "sample_id"], "target_label": tgt.at[i, "label"],
                                "target_path": tgt.at[i, "path"], "source_sample_id": s["sample_id"],
                                "source_label": s["label"], "source_split": s["split"], "source_path": s["path"],
                                "verdict": ""})
        print(f"  {protocol}: max={row['max_cosine']:.3f}, flagged={row['n_flagged_at_flag_threshold']}, "
              f"excluded(group)={row['n_excluded_after_group_expansion']}/{len(tgt)}")

    for name, rows in (("summary.csv", summary_rows), ("review_pairs.csv", review_rows)):
        if rows:
            with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
    nn = pd.DataFrame(nn_rows)
    nn.to_csv(out_dir / "nearest_neighbours.csv", index=False)
    _write_review_sheet(out_dir / "review_sheet.html", review_rows)
    _plot(out_dir / "similarity_histogram.png", nn)
    (out_dir / "run_config.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(args).items()}, indent=2), encoding="utf-8")
    print(f"Wrote audit to {out_dir}")


if __name__ == "__main__":
    main()
