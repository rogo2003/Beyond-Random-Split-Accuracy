"""Numerical and prediction parity across PyTorch, ONNX, SavedModel, and TFLite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import EXPORT
from data import get_calibration_images
from evaluate_tflite import _dequantize_output, _quantize_input
from export_edge import _adapt_layout, load_checkpoint


def compare(reference: np.ndarray, candidate: np.ndarray) -> dict:
    from scipy.special import softmax

    if reference.shape != candidate.shape:
        return {"shape_match": False, "reference_shape": list(reference.shape), "candidate_shape": list(candidate.shape)}
    ref_arr = np.asarray(reference, dtype=np.float64)
    cand_arr = np.asarray(candidate, dtype=np.float64)
    difference = cand_arr - ref_arr

    p_ref = softmax(ref_arr, axis=1)
    p_cand = softmax(cand_arr, axis=1)
    kl_div = float(np.sum(p_ref * np.log((p_ref + 1e-12) / (p_cand + 1e-12)), axis=1).mean())
    agreement = float(np.mean(ref_arr.argmax(axis=1) == cand_arr.argmax(axis=1)))
    allclose = bool(np.allclose(ref_arr, cand_arr, atol=EXPORT.parity_atol, rtol=EXPORT.parity_rtol))

    return {
        "shape_match": True,
        "max_abs_error": float(np.max(np.abs(difference))),
        "mean_abs_error": float(np.mean(np.abs(difference))),
        "prediction_agreement": agreement,
        "kl_divergence": kl_div,
        "allclose": allclose,
        "parity_passed": bool(allclose or (agreement >= 0.98 and kl_div < 0.05)),
    }


# Deployment rule, fixed before any final model was exported: deploy the most compressed
# variant that passes parity with the FP32 PyTorch model, in this order.
DEPLOYMENT_ORDER = ("int8", "fp16", "fp32")


def _variant_name(path: Path) -> str:
    stem = path.stem.lower()
    for variant in ("int8", "fp16", "fp32"):
        if variant in stem:
            return variant
    return {"model_full_integer_quant": "int8", "model_float16": "fp16", "model_float32": "fp32"}.get(stem, path.stem)


def run(checkpoint: Path, manifest: Path, onnx: Path, saved_model: Path, tflite, output: Path) -> dict:
    from export_edge import make_interpreter

    tflites = [Path(p) for p in (tflite if isinstance(tflite, (list, tuple)) else [tflite])]
    model, spec, _ = load_checkpoint(checkpoint)
    arrays = list(get_calibration_images(manifest, spec.resolution, EXPORT.parity_images, seed=77))
    nchw = np.concatenate(arrays, axis=0)
    with torch.inference_mode():
        pytorch_output = model(torch.from_numpy(nchw)).numpy()

    import onnxruntime as ort
    ort_session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    onnx_output = ort_session.run(None, {ort_session.get_inputs()[0].name: nchw})[0]

    import tensorflow as tf
    signature = tf.saved_model.load(str(saved_model)).signatures["serving_default"]
    input_name, input_spec = next(iter(signature.structured_input_signature[1].items()))
    tf_input = _adapt_layout(nchw, input_spec.shape)
    # One image per call, as in deployment; some converted graphs (e.g. ShuffleNetV2 without
    # ONNX simplification) accept only batch size 1.
    try:
        saved_output = np.concatenate([
            next(iter(signature(**{input_name: tf.convert_to_tensor(item[None])}).values())).numpy()
            for item in tf_input
        ], axis=0)
        saved_report = compare(pytorch_output, saved_output)
    except Exception as error:  # reported, not fatal: the TFLite variants are what is deployed
        saved_report = {"error": f"{type(error).__name__}: {str(error)[:300]}", "parity_passed": False}

    tflite_reports = {}
    for path in tflites:
        try:
            interpreter = make_interpreter(path)
            interpreter.allocate_tensors()
            input_detail = interpreter.get_input_details()[0]
            output_detail = interpreter.get_output_details()[0]
            tflite_outputs = []
            for item in _adapt_layout(nchw, input_detail["shape"]):
                x = _quantize_input(item[None], input_detail)
                interpreter.set_tensor(input_detail["index"], x)
                interpreter.invoke()
                tflite_outputs.append(_dequantize_output(interpreter.get_tensor(output_detail["index"]), output_detail))
            result = compare(pytorch_output, np.concatenate(tflite_outputs, axis=0))
        except Exception as error:
            # e.g. a model containing TF "Flex" ops, which the standard LiteRT runtime cannot run:
            # it is not deployable as a standard TFLite model and fails parity.
            result = {"error": f"{type(error).__name__}: {str(error)[:300]}", "parity_passed": False}
        tflite_reports[_variant_name(path)] = {"tflite": str(path), **result}

    passed = [v for v in DEPLOYMENT_ORDER if tflite_reports.get(v, {}).get("parity_passed")]
    report = {
        "n_images": len(nchw),
        "pytorch_vs_onnx": compare(pytorch_output, onnx_output),
        "pytorch_vs_saved_model": saved_report,
        "pytorch_vs_tflite": tflite_reports,
        "deployment_rule": "first of " + " > ".join(DEPLOYMENT_ORDER) + " that passes parity",
        "deployed_variant": passed[0] if passed else None,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--saved-model", required=True, type=Path)
    parser.add_argument("--tflite", required=True, type=Path, nargs="+",
                        help="One or more TFLite variants (e.g. model_int8/fp16/fp32.tflite)")
    parser.add_argument("--output", type=Path, default=Path("runs/export/conversion_parity.json"))
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.manifest, args.onnx, args.saved_model, args.tflite, args.output), indent=2))


if __name__ == "__main__":
    main()
