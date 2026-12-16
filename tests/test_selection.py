import json
from pathlib import Path

from select_model import select


def _run(model_id, score, flops, role="searched", seed=0):
    backbone, rest = model_id.split("_r", 1)
    resolution, dropout = rest.split("_d")
    return {
        "model_id": model_id,
        "model_spec": {"backbone": backbone, "resolution": int(resolution), "dropout": float(dropout), "role": role},
        "seed": seed,
        "val_metrics": {"macro_f1": score, "balanced_accuracy": score, "accuracy": score, "ece": 0.05},
        "params_m": 1.0, "flops_m": flops, "checkpoint_size_mb": 2.0,
        "checkpoint": f"{model_id}_{seed}.pt", "validation_predictions": f"{model_id}_{seed}.npz",
    }


def test_selection_uses_validation_and_resource_rule(tmp_path):
    for model_id, scores, flops in [
        ("a_r224_d0.2", [0.90, 0.91, 0.89], 100.0),
        ("b_r224_d0.2", [0.92, 0.92, 0.92], 500.0),
        ("c_r224_d0.2", [0.90, 0.91, 0.89], 80.0),
    ]:
        directory = tmp_path / model_id
        directory.mkdir()
        (directory / "all_seeds.json").write_text(json.dumps([_run(model_id, score, flops, seed=i) for i, score in enumerate(scores)]))
    output = tmp_path / "selection.json"
    record = select(tmp_path, output, max_flops_m=200.0, max_params_m=3.0, max_model_size_mb=5.0)
    assert record["selected_model_id"] == "c_r224_d0.2"
    assert "test" not in record["selection_data"].lower() or "not used" in record["selection_data"].lower()
