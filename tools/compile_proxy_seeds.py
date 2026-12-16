"""Compile existing checkpoints into all_seeds.json for proxy_validation__mobilenetv3_large_075_r192_d0.2."""
import json
from pathlib import Path
import numpy as np
import torch
from metrics import classification_metrics

def main():
    p = Path("runs/tea_leaf_disease/final/proxy_validation__mobilenetv3_large_075_r192_d0.2")
    if not p.exists():
        print(f"Directory not found: {p}")
        return

    all_seeds = []
    for s in range(5):
        pt_path = p / f"seed_{s}.pt"
        npz_path = p / f"seed_{s}_validation.npz"
        if not pt_path.exists() or not npz_path.exists():
            print(f"Missing files for seed {s}: {pt_path.name} or {npz_path.name}")
            return

        ckpt = torch.load(pt_path, map_location="cpu")
        npz = np.load(npz_path)
        vm = classification_metrics(npz["y_true"], npz["logits"], list(npz["class_names"]))

        all_seeds.append({
            "model_id": "proxy_validation__mobilenetv3_large_075_r192_d0.2",
            "configuration_id": "mobilenetv3_large_075_r192_d0.2",
            "model_spec": ckpt["model_spec"],
            "seed": s,
            "best_epoch": ckpt["best_epoch"],
            "val_metrics": vm,
            "params_m": 2.716998,
            "flops_m": 102.62208,
            "checkpoint_size_mb": pt_path.stat().st_size / (1024 ** 2),
            "checkpoint": str(pt_path),
            "validation_predictions": str(npz_path),
        })

    out_file = p / "all_seeds.json"
    out_file.write_text(json.dumps(all_seeds, indent=2), encoding="utf-8")
    print(f"Successfully wrote {out_file} with all 5 seeds!")

if __name__ == "__main__":
    main()
