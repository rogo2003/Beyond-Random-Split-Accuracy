"""Export ONNX/TFLite models and audit quantization datatypes/operators."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from config import EXPORT
from data import get_calibration_images
from model_factory import build_from_spec
from model_spec import ModelSpec
from run_context import write as write_run_context


def load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    spec = ModelSpec.from_dict(checkpoint["model_spec"])
    model = build_from_spec(spec, len(checkpoint["class_to_idx"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, spec, checkpoint


def export_onnx(model, resolution: int, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, resolution, resolution)
    torch.onnx.export(
        model, dummy, output,
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18, do_constant_folding=True, dynamo=False,
    )
    return output


# onnx2tf file name -> our variant name. "full_integer_quant" with float32 I/O is the
# full-INT8 model (every operator INT8; only the input/output boundary is float32).
ONNX2TF_VARIANTS = {"fp32": "model_float32.tflite", "fp16": "model_float16.tflite",
                    "int8": "model_full_integer_quant.tflite"}
SAMPLE_FILE = "calibration_image_sample_data_20x128x128x3_float32.npy"


def _write_calibration_files(manifest: Path, resolution: int, work_dir: Path) -> Path:
    """Calibration set for INT8 (our validation images, NHWC, already normalized) and the
    small sample file onnx2tf otherwise downloads from the internet for its output check."""
    from PIL import Image

    work_dir.mkdir(parents=True, exist_ok=True)
    nchw = np.concatenate(list(get_calibration_images(manifest, resolution, EXPORT.calibration_images, seed=0)))
    calib = work_dir / "calibration_nhwc.npy"
    np.save(calib, nchw.transpose(0, 2, 3, 1).astype(np.float32))
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    sample = [np.asarray(Image.fromarray(np.uint8(np.clip((x.transpose(1, 2, 0) * std + mean) * 255, 0, 255)))
                         .resize((128, 128)), dtype=np.float32) / 255.0 for x in nchw[:20]]
    np.save(work_dir / SAMPLE_FILE, np.stack(sample).astype(np.float32))
    return calib


def convert_onnx_to_saved_model(onnx_path: Path, saved_model_dir: Path, calibration: Path | None = None) -> Path:
    """ONNX -> SavedModel with onnx2tf, which also writes the TFLite variants.

    With ``calibration`` (NHWC .npy, already normalized), onnx2tf also produces the
    INT8 models, calibrated on those images with mean 0 and std 1 (no re-normalization).
    """
    if saved_model_dir.exists():
        shutil.rmtree(saved_model_dir)
    onnx_path, saved_model_dir = onnx_path.resolve(), saved_model_dir.resolve()
    # Run onnx2tf from the current interpreter so it works without the venv's Scripts dir on PATH.
    command = [sys.executable, "-m", "onnx2tf", "-i", str(onnx_path), "-o", str(saved_model_dir), "--non_verbose"]
    if calibration is not None:
        command += ["-oiqt", "-iqd", "float32", "-oqd", "float32",
                    "-cind", "image", str(calibration.resolve()), "[[[[0.0,0.0,0.0]]]]", "[[[[1.0,1.0,1.0]]]]"]
    # onnx2tf reads SAMPLE_FILE from its working directory before trying to download it.
    cwd = calibration.parent if calibration is not None else saved_model_dir.parent
    # onnx2tf calls helper tools (e.g. onnxsim) as commands; without this env's Scripts dir on
    # PATH the ONNX simplification is silently skipped and INT8 conversion can fail.
    scripts = str(Path(sys.executable).parent)
    with_onnxsim = dict(os.environ, PATH=scripts + os.pathsep + os.environ.get("PATH", ""))
    without_onnxsim = dict(os.environ, PATH=os.pathsep.join(
        p for p in os.environ.get("PATH", "").split(os.pathsep) if Path(p) != Path(scripts)))
    # First with ONNX simplification (onnxsim), the converter's default. If the converted graph
    # is invalid (seen for the channel shuffle of ShuffleNetV2), retry with onnxsim unavailable:
    # onnx2tf then skips only the simplifier and keeps its other graph clean-up, which converts
    # such models correctly (unlike its -nuo flag, which disables more and failed in our tests).
    for attempt, env in (("simplified", with_onnxsim), ("not_simplified", without_onnxsim)):
        if saved_model_dir.exists():
            shutil.rmtree(saved_model_dir)
        # onnxsim overwrites its input file, so every attempt converts a fresh copy and the
        # exported model.onnx (used for the parity check) stays exactly as exported.
        # onnx2tf names its .tflite outputs after the input file, so the copy keeps the name.
        work_onnx = saved_model_dir.parent / f"work_{attempt}" / onnx_path.name
        work_onnx.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_path, work_onnx)
        attempt_command = [str(work_onnx) if part == str(onnx_path) else part for part in command]
        result = subprocess.run(attempt_command, capture_output=True, text=True, cwd=str(cwd), env=env)
        log = saved_model_dir.parent / f"onnx2tf_{attempt}"
        log.with_suffix(".stdout.log").write_text(result.stdout, encoding="utf-8")
        log.with_suffix(".stderr.log").write_text(result.stderr, encoding="utf-8")
        if attempt == "simplified" and "Failed to optimize the onnx file" in result.stdout + result.stderr:
            raise RuntimeError("onnx2tf could not run the ONNX simplifier (is onnxsim installed?)")
        if result.returncode == 0 and (saved_model_dir / "model_float32.tflite").exists():
            (saved_model_dir / "onnx2tf_route.txt").write_text(attempt, encoding="utf-8")
            return saved_model_dir
    raise RuntimeError(f"onnx2tf failed with and without simplification; inspect logs under {saved_model_dir.parent}")


def _adapt_layout(array: np.ndarray, input_shape) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    shape = list(input_shape)
    if len(shape) != 4:
        return array
    # Calibration helper emits NCHW. Convert when the TF signature is NHWC.
    if shape[-1] == 3 and array.shape[1] == 3:
        return np.transpose(array, (0, 2, 3, 1))
    return array


def export_tflite(
    saved_model_dir: Path,
    output: Path,
    quantize: str,
    manifest: Path,
    resolution: int,
    integer_io: bool = False,
) -> Path:
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    signature = tf.saved_model.load(str(saved_model_dir)).signatures["serving_default"]
    input_spec = next(iter(signature.structured_input_signature[1].values()))
    input_shape = input_spec.shape

    if quantize == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif quantize == "int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        def representative_dataset():
            for array in get_calibration_images(manifest, resolution, EXPORT.calibration_images, seed=0):
                yield [_adapt_layout(array, input_shape)]

        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if integer_io:
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
    elif quantize != "none":
        raise ValueError("quantize must be one of: none, fp16, int8")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(converter.convert())
    return output


def make_interpreter(path: Path):
    """TFLite interpreter on the reference kernels, without default delegates.

    Prefers the LiteRT interpreter (ai_edge_litert), which replaces the deprecated
    tf.lite.Interpreter; the latter crashed natively on some INT8 models on Windows.
    """
    try:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
    except ImportError:
        import tensorflow as tf
        Interpreter, OpResolverType = tf.lite.Interpreter, tf.lite.experimental.OpResolverType
    return Interpreter(model_path=str(path),
                       experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)


def audit_tflite(path: Path, quantize: str | None = None) -> dict:
    # Audit the operators stored in the file. With default delegates, XNNPACK replaces
    # most of the graph by DELEGATE nodes, which would be miscounted as float fallback.
    interpreter = make_interpreter(path)
    interpreter.allocate_tensors()
    tensor_details = {item["index"]: item for item in interpreter.get_tensor_details()}
    ops = []
    float_fallback_ops = []
    for detail in interpreter._get_ops_details():  # official interpreter exposes this diagnostic helper
        inputs = [tensor_details[i] for i in detail["inputs"] if i in tensor_details and i >= 0]
        outputs = [tensor_details[i] for i in detail["outputs"] if i in tensor_details and i >= 0]
        input_dtypes = sorted({str(item["dtype"]) for item in inputs})
        output_dtypes = sorted({str(item["dtype"]) for item in outputs})
        record = {"op_name": detail["op_name"], "input_dtypes": input_dtypes, "output_dtypes": output_dtypes}
        ops.append(record)
        if detail["op_name"] not in {"QUANTIZE", "DEQUANTIZE"} and any("float32" in x for x in input_dtypes + output_dtypes):
            float_fallback_ops.append(record)

    tensors_by_dtype = {}
    for detail in tensor_details.values():
        key = str(detail["dtype"])
        tensors_by_dtype[key] = tensors_by_dtype.get(key, 0) + 1
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    # Only an int8 export is actually expected to have every op quantized;
    # for "none"/"fp16" exports nearly all ops legitimately stay float32, so
    # reporting a float-fallback count there would misleadingly read as a
    # quantization failure rather than the requested, by-design behavior.
    int8_requested = quantize == "int8"
    return {
        "model_size_kb": path.stat().st_size / 1024.0,
        "inputs": [{"name": x["name"], "shape": x["shape"].tolist(), "dtype": str(x["dtype"]),
                    "quantization": list(x["quantization"])} for x in inputs],
        "outputs": [{"name": x["name"], "shape": x["shape"].tolist(), "dtype": str(x["dtype"]),
                     "quantization": list(x["quantization"])} for x in outputs],
        "tensors_by_dtype": tensors_by_dtype,
        "operator_count": len(ops),
        "operators": ops,
        "float_fallback_applicable": int8_requested,
        "float_fallback_operator_count": len(float_fallback_ops) if int8_requested else None,
        "float_fallback_operators": float_fallback_ops if int8_requested else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--legacy-converter", action="store_true",
                        help="Old route (TFLiteConverter on the SavedModel, one mode per run). It failed for "
                             "ShuffleNetV2 and is kept only for comparison.")
    parser.add_argument("--quantize", choices=["none", "fp16", "int8"], default=EXPORT.quantize,
                        help="Legacy converter only.")
    parser.add_argument("--integer-io", action="store_true", help="Legacy converter only.")
    parser.add_argument("--output-dir", type=Path, default=EXPORT.output_dir)
    args = parser.parse_args()

    model, spec, checkpoint = load_checkpoint(args.checkpoint)
    run_dir = args.output_dir / spec.model_id() / f"seed_{checkpoint['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_onnx(model, spec.resolution, run_dir / "model.onnx")
    if args.legacy_converter:
        # Previous route: TFLiteConverter on the SavedModel, one quantization mode per run.
        saved_model = convert_onnx_to_saved_model(onnx_path, run_dir / "saved_model")
        suffix = "int8_io" if args.quantize == "int8" and args.integer_io else args.quantize
        tflites = {args.quantize: export_tflite(saved_model, run_dir / f"model_{suffix}.tflite", args.quantize,
                                                args.manifest, spec.resolution, args.integer_io)}
    else:
        # One onnx2tf pass writes FP32, FP16 and full-INT8 models (INT8 calibrated on
        # EXPORT.calibration_images validation images); all three are kept and audited.
        calibration = _write_calibration_files(args.manifest, spec.resolution, run_dir / "calibration")
        saved_model = convert_onnx_to_saved_model(onnx_path, run_dir / "saved_model", calibration)
        tflites, not_produced = {}, []
        for variant, name in ONNX2TF_VARIANTS.items():
            source = saved_model / name
            if not source.exists():
                # e.g. INT8 calibration fails when a layer needs TF "Flex" ops; the variant is
                # reported as not produced and the deployment rule moves to the next one.
                not_produced.append(variant)
                continue
            tflites[variant] = run_dir / f"model_{variant}.tflite"
            shutil.copy2(source, tflites[variant])
        if "fp32" in not_produced or "fp16" in not_produced:
            raise RuntimeError(f"onnx2tf did not write the FP32/FP16 models; inspect logs under {run_dir}")
    audits = {variant: audit_tflite(path, quantize=variant) for variant, path in tflites.items()}
    record = {
        "model_id": spec.model_id(), "seed": checkpoint["seed"], "checkpoint": str(args.checkpoint),
        "converter": "TFLiteConverter (legacy)" if args.legacy_converter else "onnx2tf",
        "onnx2tf_route": None if args.legacy_converter else (saved_model / "onnx2tf_route.txt").read_text(encoding="utf-8"),
        "variants_not_produced": [] if args.legacy_converter else not_produced,
        "calibration_images": EXPORT.calibration_images,
        "onnx": str(onnx_path), "saved_model": str(saved_model),
        "variants": {variant: {"tflite": str(tflites[variant]), **audits[variant]} for variant in tflites},
    }
    (run_dir / "quantization_audit.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    write_run_context(run_dir / "run_context.json", record)
    int8 = audits.get("int8")
    if EXPORT.require_integer_ops and int8 and int8["float_fallback_operator_count"]:
        raise RuntimeError("Float fallback operators detected; inspect quantization_audit.json")
    print(json.dumps({variant: {k: audits[variant][k] for k in ("model_size_kb", "operator_count", "float_fallback_operator_count")}
                      for variant in audits}, indent=2))
    print(f"Next: conversion_parity.py --checkpoint {args.checkpoint} --manifest {args.manifest} "
          f"--onnx {onnx_path} --saved-model {saved_model} --tflite " + " ".join(str(p) for p in tflites.values()))


if __name__ == "__main__":
    main()
