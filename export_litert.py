"""PyTorch -> LiteRT (FP32, FP16, INT8) with Google's litert-torch and ai-edge-quantizer.

This converts the PyTorch model directly (torch.export), without ONNX, so the channel
layout of every operator is handled by the converter itself. It is the primary edge
route: onnx2tf (export_edge.py) mis-handled the channel shuffle of ShuffleNetV2.

litert-torch is published for Linux and macOS only, so this script runs in WSL; the
Windows wrapper export_edge_litert.py prepares the image arrays and calls it. It writes,
per checkpoint:

  model_fp32.tflite   litert_torch.convert
  model_fp16.tflite   weight-only float casting to 16 bit (activations float32)
  model_int8.tflite   full-integer static quantization (recipe static_wi8_ai8, per-channel
                      INT8 weights, INT8 activations, INT8 input/output with stored scale
                      and zero point), calibrated on the given calibration images
  quantization_audit.json   operators and data types of every variant
  conversion_parity.json    PyTorch vs each variant on the parity images, and the
                            deployed variant under the rule in conversion_parity.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conversion_parity import DEPLOYMENT_ORDER, compare  # noqa: E402
from evaluate_tflite import _dequantize_output, _quantize_input  # noqa: E402
from export_edge import audit_tflite, load_checkpoint, make_interpreter  # noqa: E402


def convert(model, sample: np.ndarray, output_dir: Path, calibration: np.ndarray) -> dict:
    import litert_torch
    from ai_edge_quantizer import qtyping, quantizer, recipe
    from ai_edge_quantizer.algorithm_manager import AlgorithmName

    fp32 = output_dir / "model_fp32.tflite"
    litert_torch.convert(model, (torch.from_numpy(sample),)).export(str(fp32))
    paths, failures = {"fp32": fp32}, {}

    try:
        qt = quantizer.Quantizer(str(fp32))
        qt.add_weight_only_config(regex=".*", operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
                                  num_bits=16, algorithm_key=AlgorithmName.FLOAT_CASTING)
        paths["fp16"] = output_dir / "model_fp16.tflite"
        qt.quantize().export_model(str(paths["fp16"]), overwrite=True)
    except Exception as error:  # reported as "not produced"; the deployment rule moves on
        failures["fp16"] = f"{type(error).__name__}: {str(error)[:300]}"
        paths.pop("fp16", None)

    try:
        qt = quantizer.Quantizer(str(fp32))
        qt.load_quantization_recipe(recipe.static_wi8_ai8())
        signatures = make_interpreter(fp32).get_signature_list()
        key = next(iter(signatures))
        input_name = signatures[key]["inputs"][0]
        calibration_result = qt.calibrate({key: [{input_name: item[None]} for item in calibration]})
        paths["int8"] = output_dir / "model_int8.tflite"
        qt.quantize(calibration_result).export_model(str(paths["int8"]), overwrite=True)
    except Exception as error:
        failures["int8"] = f"{type(error).__name__}: {str(error)[:300]}"
        paths.pop("int8", None)
    return {"paths": paths, "failures": failures}


def predict(path: Path, images: np.ndarray) -> np.ndarray:
    interpreter = make_interpreter(path)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    outputs = []
    for item in images:  # litert-torch keeps the PyTorch NCHW input layout
        interpreter.set_tensor(input_detail["index"], _quantize_input(item[None], input_detail))
        interpreter.invoke()
        outputs.append(_dequantize_output(interpreter.get_tensor(output_detail["index"]), output_detail))
    return np.concatenate(outputs, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path, help="NCHW .npy, preprocessed as for evaluation")
    parser.add_argument("--parity", required=True, type=Path, help="NCHW .npy, preprocessed as for evaluation")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    import litert_torch

    model, spec, checkpoint = load_checkpoint(args.checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    calibration = np.load(args.calibration).astype(np.float32)
    parity = np.load(args.parity).astype(np.float32)
    with torch.inference_mode():
        reference = model(torch.from_numpy(parity)).numpy()

    result = convert(model, calibration[:1], args.output_dir, calibration)
    audits, reports = {}, {}
    for variant, path in result["paths"].items():
        audits[variant] = {"tflite": str(path), **audit_tflite(path, quantize="int8" if variant == "int8" else variant)}
        try:
            reports[variant] = {"tflite": str(path), **compare(reference, predict(path, parity))}
        except Exception as error:
            reports[variant] = {"tflite": str(path), "error": f"{type(error).__name__}: {str(error)[:300]}",
                                "parity_passed": False}
    for audit in audits.values():
        flex = [op for op in audit["operators"] if "FLEX" in op["op_name"].upper() or "CUSTOM" in op["op_name"].upper()]
        audit["flex_or_custom_operator_count"] = len(flex)
        if flex:  # not runnable on a standard LiteRT runtime
            reports[Path(audit["tflite"]).stem.replace("model_", "")]["parity_passed"] = False

    passed = [v for v in DEPLOYMENT_ORDER if reports.get(v, {}).get("parity_passed")]
    versions = {"torch": torch.__version__, "litert_torch": getattr(litert_torch, "__version__", "unknown")}
    try:
        from importlib.metadata import version
        versions.update({p: version(p) for p in ("ai-edge-quantizer", "ai-edge-litert", "litert-converter")})
    except Exception:
        pass
    common = {"model_id": spec.model_id(), "seed": checkpoint["seed"], "checkpoint": str(args.checkpoint),
              "converter": "litert-torch + ai-edge-quantizer", "versions": versions,
              "calibration_images": int(len(calibration)), "parity_images": int(len(parity))}
    (args.output_dir / "quantization_audit.json").write_text(json.dumps(
        {**common, "variants": audits, "variants_not_produced": result["failures"]}, indent=2), encoding="utf-8")
    (args.output_dir / "conversion_parity.json").write_text(json.dumps(
        {**common, "n_images": int(len(parity)), "pytorch_vs_tflite": reports,
         "deployment_rule": "first of " + " > ".join(DEPLOYMENT_ORDER) + " that passes parity",
         "deployed_variant": passed[0] if passed else None}, indent=2), encoding="utf-8")
    for variant, report in reports.items():
        line = (f"agreement {report['prediction_agreement']:.3f}  max_abs {report['max_abs_error']:.3g}  "
                f"KL {report['kl_divergence']:.4f}" if "prediction_agreement" in report else report.get("error", ""))
        print(f"{variant:5s} {audits[variant]['model_size_kb']:7.0f} KB  {line}  passed {report['parity_passed']}")
    for variant, error in result["failures"].items():
        print(f"{variant:5s} not produced: {error}")
    print("deployed:", passed[0] if passed else None)


if __name__ == "__main__":
    main()
