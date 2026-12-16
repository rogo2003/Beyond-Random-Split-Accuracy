"""Sensitivity analysis: does a transfer-aware selection rule trade size for robustness?

The primary rule selects on in-domain validation macro-F1, which favoured the
smallest backbone; that model transferred worst. This analysis re-selects from
the SAME eligible Pareto candidates (same resource limits, same checkpoints)
with a rule that also rewards performance on an unseen domain, while keeping
the final target untouched:

  for each source S and target T (T != S), the third study dataset V
  (V != S, T) acts as the validation domain. For every candidate checkpoint,
  score = mean( in-domain validation macro-F1 on S,
                cross-domain validation macro-F1 on V's validation split,
                restricted to the classes S and V share ).
  Configuration: highest median score over its 5 seeds (ties: fewer FLOPs,
  fewer parameters); seed: highest score.

The re-selected checkpoint and the standard (locked) checkpoint are then each
evaluated once on T's test split (classes S and T share) and on S's own test
split. V images that duplicate an S training/validation image are removed, as
in the transfer protocol. Candidates are loaded once and their V-validation
predictions cached per (S, V).

Reads runs/ and data/manifests/; writes audits/transfer_selection/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import open_image  # model inputs come from the shared image cache

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "audits" / "transfer_selection"
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]


def _load_images(paths):
    images = []
    for p in paths:
        with open_image(p) as image:
            images.append(image.convert("RGB"))
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", nargs="+", default=DATASETS)
    parser.add_argument("--max-candidates", type=int, help="Smoke test: only the first N eligible configurations")
    parser.add_argument("--max-seeds", type=int, help="Smoke test: only the first N seeds per configuration")
    parser.add_argument("--hamming", type=int)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    import torch

    from config import DATA, FINAL
    from data import build_transforms, load_manifest, normalize_name
    from external_test import _decontaminate, _macro_f1, _restrict, load_taxonomy
    from model_factory import build_from_spec
    from model_spec import ModelSpec
    from select_model import load_all_seeds_runs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    taxonomy = load_taxonomy()
    tau = args.hamming if args.hamming is not None else DATA.near_duplicate_hamming
    manifests = {d: load_manifest(ROOT / "data" / "manifests" / f"{d}.csv", verify_paths=False) for d in DATASETS}

    def split_rows(d, split):
        m = manifests[d]
        return m[m["include"] & (m["split"] == split) & ~m["is_augmented"]]

    def shared(a, b):
        return sorted({c for c in taxonomy[a].values() if c} & {c for c in taxonomy[b].values() if c})

    def predict(checkpoint_path, spec, n_classes, images, batch=64):
        model = build_from_spec(spec, n_classes, pretrained=False)
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"])
        model.to(device).eval()
        transform = build_transforms(spec.resolution, train=False)
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), batch):
                x = torch.stack([transform(im) for im in images[i:i + batch]]).to(device)
                out.append(torch.softmax(model(x), 1).cpu().numpy())
        return np.concatenate(out)

    candidate_rows, result_rows = [], []
    for source in args.sources:
        selection_path = ROOT / "runs" / source / "selection" / "selection.json"
        if not selection_path.exists():
            print(f"{source}: no locked selection yet, skipped")
            continue
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        runs = load_all_seeds_runs(ROOT / "runs" / source / "final", role="searched")
        per_config = runs.groupby("model_id").agg(params_m=("params_m", "median"), flops_m=("flops_m", "median"),
                                                  size_mb=("checkpoint_size_mb", "median")).reset_index()
        eligible = per_config[(per_config["params_m"] <= FINAL.max_params_m) & (per_config["flops_m"] <= FINAL.max_flops_m)
                              & (per_config["size_mb"] <= FINAL.max_model_size_mb)].sort_values("model_id")
        if args.max_candidates:
            keep = set(eligible["model_id"].head(args.max_candidates)) | {selection["selected_model_id"]}
            eligible = eligible[eligible["model_id"].isin(keep)]
        runs = runs[runs["model_id"].isin(eligible["model_id"])].sort_values(["model_id", "seed"])
        if args.max_seeds:
            runs = runs.groupby("model_id").head(args.max_seeds)
        src_trainval = pd.concat([split_rows(source, "train"), split_rows(source, "val")])
        for target in [d for d in DATASETS if d != source]:
            validation_domain = next(d for d in DATASETS if d not in (source, target))
            v_classes, t_classes = shared(source, validation_domain), shared(source, target)
            v_rows = split_rows(validation_domain, "val")
            v_rows = v_rows.assign(canon=v_rows["label"].map(lambda l: taxonomy[validation_domain].get(normalize_name(l))))
            v_rows, _ = _decontaminate(v_rows[v_rows["canon"].isin(v_classes)], src_trainval, tau)
            v_images = _load_images(v_rows["path"])
            y_v = v_rows["canon"].map(v_classes.index).to_numpy()
            scored = []
            for run in runs.itertuples():
                spec = ModelSpec(run.backbone, int(run.resolution), float(run.dropout), "searched")
                class_to_idx = torch.load(run.checkpoint, map_location="cpu", weights_only=False)["class_to_idx"]
                probs = predict(run.checkpoint, spec, len(class_to_idx), v_images)
                cross = _macro_f1(y_v, _restrict(probs, class_to_idx, taxonomy[source], v_classes), len(v_classes))
                scored.append({"source": source, "target": target, "validation_domain": validation_domain,
                               "model_id": run.model_id, "seed": int(run.seed), "checkpoint": run.checkpoint,
                               "in_domain_val_macro_f1": run.val_macro_f1, "cross_domain_val_macro_f1": cross,
                               "score": (run.val_macro_f1 + cross) / 2, "params_m": run.params_m, "flops_m": run.flops_m})
            scored = pd.DataFrame(scored)
            candidate_rows.append(scored)
            config = scored.groupby("model_id").agg(score=("score", "median"), flops_m=("flops_m", "median"),
                                                    params_m=("params_m", "median")).reset_index()
            best = config.sort_values(["score", "flops_m", "params_m"], ascending=[False, True, True]).iloc[0]["model_id"]
            best_run = scored[scored["model_id"] == best].sort_values(["score", "seed"], ascending=[False, True]).iloc[0]

            t_rows = split_rows(target, "test")
            t_rows = t_rows.assign(canon=t_rows["label"].map(lambda l: taxonomy[target].get(normalize_name(l))))
            t_rows, _ = _decontaminate(t_rows[t_rows["canon"].isin(t_classes)], src_trainval, tau)
            t_images = _load_images(t_rows["path"])
            y_t = t_rows["canon"].map(t_classes.index).to_numpy()
            s_rows = split_rows(source, "test")
            s_images = _load_images(s_rows["path"])
            for rule, model_id, checkpoint in (("standard (locked)", selection["selected_model_id"], selection["selected_checkpoint"]),
                                               ("transfer-aware", best, best_run["checkpoint"])):
                ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
                spec = ModelSpec.from_dict(ck["model_spec"])
                class_to_idx = ck["class_to_idx"]
                p_t = _restrict(predict(checkpoint, spec, len(class_to_idx), t_images), class_to_idx, taxonomy[source], t_classes)
                p_s = predict(checkpoint, spec, len(class_to_idx), s_images).argmax(1)
                y_s = s_rows["label"].map(class_to_idx).to_numpy()
                info = per_config.set_index("model_id").loc[model_id]
                result_rows.append({"source": source, "target": target, "validation_domain": validation_domain,
                                    "rule": rule, "model_id": model_id, "params_m": info["params_m"],
                                    "flops_m": info["flops_m"], "in_domain_test_macro_f1": _macro_f1(y_s, p_s, len(class_to_idx)),
                                    "target_test_macro_f1": _macro_f1(y_t, p_t, len(t_classes)),
                                    "n_target_images": len(y_t)})
            print(f"{source} -> {target} (validation domain {validation_domain}): transfer-aware pick {best}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if candidate_rows:
        pd.concat(candidate_rows).drop(columns=["checkpoint"]).to_csv(args.output_dir / "candidate_scores.csv", index=False)
    results = pd.DataFrame(result_rows)
    results.to_csv(args.output_dir / "transfer_selection_results.csv", index=False)
    if not results.empty:
        print(results[["source", "target", "rule", "model_id", "params_m", "in_domain_test_macro_f1",
                       "target_test_macro_f1"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
