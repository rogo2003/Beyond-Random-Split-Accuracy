"""Post-conversion TFLite evaluation on the locked raw test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from config import FINAL
from data import load_test, unpack_batch
from export_edge import _adapt_layout
from metrics import classification_metrics


def _quantize_input(array: np.ndarray, detail: dict) -> np.ndarray:
    dtype = detail["dtype"]
    if not np.issubdtype(dtype, np.integer):
        return array.astype(dtype)
    scale, zero = detail["quantization"]
    if not scale:
        raise ValueError("Integer input has no quantization scale")
    info = np.iinfo(dtype)
    return np.clip(np.round(array / scale + zero), info.min, info.max).astype(dtype)


def _dequantize_output(array: np.ndarray, detail: dict) -> np.ndarray:
    if not np.issubdtype(array.dtype, np.integer):
        return array.astype(np.float32)
    scale, zero = detail["quantization"]
    if not scale:
        raise ValueError("Integer output has no quantization scale")
    return (array.astype(np.float32) - zero) * scale


def evaluate(tflite_path: Path, manifest: Path, checkpoint: Path, output: Path) -> dict:
    import torch

    from export_edge import make_interpreter  # LiteRT reference kernels, as in the parity audit
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    spec = ckpt["model_spec"]
    test_ds, class_to_idx = load_test(manifest, int(spec["resolution"]))
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=FINAL.num_workers)

    interpreter = make_interpreter(tflite_path)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    outputs, labels, sample_ids = [], [], []
    for batch in loader:
        x, y, ids = unpack_batch(batch)
        array = _adapt_layout(x.numpy(), input_detail["shape"])
        interpreter.set_tensor(input_detail["index"], _quantize_input(array, input_detail))
        interpreter.invoke()
        outputs.append(_dequantize_output(interpreter.get_tensor(output_detail["index"]), output_detail))
        labels.append(y.numpy())
        sample_ids.extend(list(ids))
    output_values = np.concatenate(outputs)
    y_true = np.concatenate(labels)
    metrics = classification_metrics(y_true, output_values, class_names, FINAL.ece_bins)
    output.parent.mkdir(parents=True, exist_ok=True)
    pred_path = output.with_suffix(".npz")
    np.savez_compressed(pred_path, y_true=y_true, model_output=output_values,
                        sample_ids=np.asarray(sample_ids), class_names=np.asarray(class_names))
    report = {
        "model_id": spec.get("model_id"), "tflite": str(tflite_path),
        "checkpoint": str(checkpoint), "metrics": metrics,
        "input_dtype": str(input_detail["dtype"]), "output_dtype": str(output_detail["dtype"]),
        "predictions": str(pred_path),
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tflite", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/export/tflite_test_metrics.json"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.tflite, args.manifest, args.checkpoint, args.output), indent=2))


if __name__ == "__main__":
    main()
