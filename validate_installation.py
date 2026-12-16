"""Fast preflight validation before allocating training resources."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

REQUIRED_IMPORTS = [
    "numpy", "pandas", "PIL", "sklearn", "scipy", "torch", "torchvision",
    "timm", "pymoo", "thop",
]
OPTIONAL_EXPORT_IMPORTS = ["onnx", "onnxruntime", "tensorflow"]
OPTIONAL_XAI_IMPORTS = ["pytorch_grad_cam"]


def check_imports(names: list[str]) -> dict:
    result = {}
    for name in names:
        try:
            module = importlib.import_module(name)
            result[name] = {"available": True, "version": getattr(module, "__version__", "unknown")}
        except Exception as exc:
            result[name] = {"available": False, "error": f"{exc.__class__.__name__}: {exc}"}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/preflight.json"))
    args = parser.parse_args()

    report = {
        "core_imports": check_imports(REQUIRED_IMPORTS),
        "export_imports": check_imports(OPTIONAL_EXPORT_IMPORTS),
        "xai_imports": check_imports(OPTIONAL_XAI_IMPORTS),
    }
    core_failures = [name for name, value in report["core_imports"].items() if not value["available"]]

    # data.py and model_factory.py import torch/torchvision at module load
    # time; deferring these imports until core dependencies are confirmed
    # present lets this preflight tool report exactly which packages are
    # missing instead of crashing with a raw ImportError on the very first
    # missing one -- defeating the purpose of a graceful preflight check.
    if not core_failures:
        from model_factory import build_from_spec, count_flops_millions, count_params_millions
        from model_spec import ModelSpec

        spec = ModelSpec("mobilenetv3_small_050", 128, 0.1, "preflight")
        model = build_from_spec(spec, num_classes=6, pretrained=False)
        report["model_smoke_test"] = {
            "model_id": spec.model_id(),
            "params_m": count_params_millions(model),
            "flops_m": count_flops_millions(model, spec.resolution),
        }

    if args.manifest:
        if core_failures:
            report["manifest_integrity"] = {"skipped": "core dependencies missing"}
        else:
            from data import load_manifest, verify_split_integrity

            manifest = load_manifest(args.manifest)
            report["manifest_integrity"] = verify_split_integrity(manifest)
            report["manifest_rows"] = int(len(manifest))
            report["included_rows"] = int(manifest["include"].sum())

    report["core_ready"] = not core_failures
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if core_failures:
        raise SystemExit("Missing core dependencies: " + ", ".join(core_failures))


if __name__ == "__main__":
    main()
