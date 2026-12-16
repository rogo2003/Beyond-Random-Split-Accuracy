"""Measured CPU inference latency of every locked model.

FLOPs and parameter counts are proxies; this measures wall-clock latency under
one protocol for the selected models and all baselines:

* Each distinct locked architecture (backbone, resolution) is exported to ONNX
  (opset 18, as in export_edge.py) and timed with ONNX Runtime on the CPU with
  one intra-op and one inter-op thread, batch size 1, random input.
* 20 warm-up runs, then 200 timed runs, repeated 5 times; we report the median
  latency (ms), its interquartile range over all timed runs, and the spread of
  the 5 repetition medians.
* PyTorch eager CPU latency (1 thread) is measured the same way as a check.
* CPU model and CPU load before and after are recorded. Latency is only
  comparable when the machine is otherwise idle; a warning is written when the
  load exceeds 20%.

Writes ONNX files and results under audits/latency/. Timing does not depend
on the trained weights, but the locked checkpoints are loaded so the exported
graph is exactly the deployed one.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "audits" / "latency"
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]


def _powershell(command: str) -> str:
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def cpu_load_percent() -> float | None:
    out = _powershell("(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average")
    try:
        return float(out)
    except ValueError:
        return None


def _time(run, warmup: int, runs: int, repeats: int) -> np.ndarray:
    for _ in range(warmup):
        run()
    times = np.empty((repeats, runs))
    for r in range(repeats):
        for i in range(runs):
            start = time.perf_counter_ns()
            run()
            times[r, i] = (time.perf_counter_ns() - start) / 1e6
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--limit", type=int, help="Only the first N architectures (smoke test)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    import onnxruntime as ort
    import torch

    from export_edge import export_onnx
    from model_factory import build_from_spec, count_flops_millions, count_params_millions
    from model_spec import ModelSpec

    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    architectures = {}
    for dataset in args.datasets:
        root = ROOT / "runs" / dataset
        selection = root / "selection" / "selection.json"
        if not selection.exists():
            continue
        selected_id = json.loads(selection.read_text(encoding="utf-8"))["selected_model_id"]
        for path in sorted((root / "test_evaluation").glob("*/seed_*/test_metrics.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            checkpoint = torch.load(record["checkpoint"], map_location="cpu", weights_only=False)
            spec = ModelSpec.from_dict(checkpoint["model_spec"])
            key = (spec.backbone, spec.resolution)
            entry = architectures.setdefault(key, {"spec": spec, "checkpoint": checkpoint, "used_by": []})
            entry["used_by"].append(f"{dataset}:{'selected' if record['model_id'] == selected_id else 'baseline'}")
    keys = sorted(architectures)[: args.limit] if args.limit else sorted(architectures)

    cpu_name = _powershell("(Get-CimInstance Win32_Processor).Name") or platform.processor()
    load_before = cpu_load_percent()
    rows = []
    for backbone, resolution in keys:
        entry = architectures[(backbone, resolution)]
        spec, checkpoint = entry["spec"], entry["checkpoint"]
        model = build_from_spec(spec, len(checkpoint["class_to_idx"]), pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        onnx_path = args.output_dir / "onnx" / f"{backbone}_r{resolution}.onnx"
        export_onnx(model, resolution, onnx_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        x = np.random.default_rng(0).standard_normal((1, 3, resolution, resolution)).astype(np.float32)
        ort_times = _time(lambda: session.run(None, {name: x}), args.warmup, args.runs, args.repeats)
        tx = torch.from_numpy(x)

        def torch_run():
            with torch.inference_mode():
                model(tx)

        torch_times = _time(torch_run, args.warmup, args.runs, args.repeats)
        rows.append({
            "backbone": backbone, "resolution": resolution, "used_by": ";".join(entry["used_by"]),
            "params_m": count_params_millions(model), "flops_m": count_flops_millions(model, resolution),
            "onnx_median_ms": float(np.median(ort_times)),
            "onnx_iqr_ms": float(np.subtract(*np.percentile(ort_times, [75, 25]))),
            "onnx_repeat_median_min_ms": float(np.median(ort_times, axis=1).min()),
            "onnx_repeat_median_max_ms": float(np.median(ort_times, axis=1).max()),
            "torch_median_ms": float(np.median(torch_times)),
            "torch_iqr_ms": float(np.subtract(*np.percentile(torch_times, [75, 25]))),
            "onnx_size_mb": onnx_path.stat().st_size / 2 ** 20,
        })
        print(f"{backbone} r{resolution}: ONNX {rows[-1]['onnx_median_ms']:.2f} ms, torch {rows[-1]['torch_median_ms']:.2f} ms")
    load_after = cpu_load_percent()
    frame = pd.DataFrame(rows).sort_values("onnx_median_ms")
    frame.to_csv(args.output_dir / "latency_results.csv", index=False)
    context = {"cpu": cpu_name, "onnxruntime": ort.__version__, "torch": torch.__version__, "threads": 1,
               "batch_size": 1, "warmup": args.warmup, "runs": args.runs, "repeats": args.repeats,
               "cpu_load_percent_before": load_before, "cpu_load_percent_after": load_after,
               "warning": None if max(load_before or 0, load_after or 0) <= 20 else
               "CPU load above 20% during the benchmark; rerun on an idle machine before reporting."}
    (args.output_dir / "latency_context.json").write_text(json.dumps(context, indent=2), encoding="utf-8")
    print(frame[["backbone", "resolution", "params_m", "flops_m", "onnx_median_ms", "torch_median_ms"]].round(2).to_string(index=False))
    if context["warning"]:
        print("WARNING:", context["warning"])


if __name__ == "__main__":
    main()
