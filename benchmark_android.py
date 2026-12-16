"""Repeated on-device benchmarking with the official LiteRT benchmark_model binary.

The wrapper records run-level inference averages and reports p50/p90 across
independent repetitions, together with initialization, warmup, peak memory,
device properties, delegate, thread count, and battery temperature.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess

import numpy as np
from datetime import datetime, timezone
from pathlib import Path

from config import EXPORT


def _run(command, timeout=600):
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout)


def check_device() -> str:
    result = _run(["adb", "devices"])
    devices = [line.split()[0] for line in result.stdout.splitlines()[1:] if line.strip().endswith("device")]
    if not devices:
        raise RuntimeError(f"No authorized Android device found. adb output:\n{result.stdout}")
    return devices[0]


def adb_prop(device: str, name: str) -> str:
    return _run(["adb", "-s", device, "shell", "getprop", name]).stdout.strip()


def battery_temperature_c(device: str):
    output = _run(["adb", "-s", device, "shell", "dumpsys", "battery"]).stdout
    match = re.search(r"temperature:\s*(\d+)", output)
    return float(match.group(1)) / 10.0 if match else None


def _shell(device: str, command: str) -> str:
    return _run(["adb", "-s", device, "shell", command]).stdout.strip()


def device_metadata(device: str) -> dict:
    # CPU part IDs from /proc/cpuinfo: 0xd05 = Cortex-A55, 0xd0b = Cortex-A76, etc.
    max_freqs = _shell(device, "cat /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq").split()
    battery = _shell(device, "dumpsys battery")
    level = re.search(r"level:\s*(\d+)", battery)
    mem = re.search(r"MemTotal:\s*(\d+)", _shell(device, "cat /proc/meminfo"))
    return {
        "serial": device,
        "manufacturer": adb_prop(device, "ro.product.manufacturer"),
        "brand": adb_prop(device, "ro.product.brand"),
        "marketname": adb_prop(device, "ro.product.marketname"),
        "model": adb_prop(device, "ro.product.model"),
        "device": adb_prop(device, "ro.product.device"),
        "soc": adb_prop(device, "ro.soc.model") or adb_prop(device, "ro.board.platform"),
        "abi": adb_prop(device, "ro.product.cpu.abi"),
        "cpu_max_freq_khz": [int(f) for f in max_freqs if f.isdigit()],
        "cpu_parts": _shell(device, "grep 'CPU part' /proc/cpuinfo | awk '{print $NF}'").split(),
        "ram_total_kb": int(mem.group(1)) if mem else None,
        "storage_data": _shell(device, "df -h /data | tail -1"),
        "android_release": adb_prop(device, "ro.build.version.release"),
        "sdk": adb_prop(device, "ro.build.version.sdk"),
        "os_build": adb_prop(device, "ro.build.version.incremental"),
        "build_fingerprint": adb_prop(device, "ro.build.fingerprint"),
        "battery_level_percent": int(level.group(1)) if level else None,
    }


def parse_output(text: str) -> dict:
    result = {}
    timing = re.search(
        r"Inference timings in us:\s*Init:\s*([\d.]+),\s*First inference:\s*([\d.]+),\s*"
        r"Warmup \(avg\):\s*([\d.]+),\s*Inference \(avg\):\s*([\d.]+)", text,
    )
    if timing:
        result.update({
            "init_ms": float(timing.group(1)) / 1000.0,
            "first_inference_ms": float(timing.group(2)) / 1000.0,
            "warmup_avg_ms": float(timing.group(3)) / 1000.0,
            "inference_avg_ms": float(timing.group(4)) / 1000.0,
        })
    # Current LiteRT builds (CompiledModel benchmark) print a summary block instead.
    for key, pattern in (("init_ms", r"Model initialization:\s*([\d.]+)\s*ms"),
                         ("first_inference_ms", r"Warmup \(first\):\s*([\d.]+)\s*ms"),
                         ("warmup_avg_ms", r"Warmup \(avg\):\s*([\d.]+)\s*ms"),
                         ("inference_avg_ms", r"Inference \(avg\):\s*([\d.]+)\s*ms")):
        match = re.search(pattern, text)
        if match and key not in result:
            result[key] = float(match.group(1))
    delegated = re.search(r"Replacing (\d+) out of (\d+) node\(s\) with delegate \((\w+)\)", text)
    if delegated:
        result.update({"delegated_nodes": int(delegated.group(1)), "total_nodes": int(delegated.group(2)),
                       "delegate_name": delegated.group(3)})
    distribution_lines = re.findall(
        r"count=(\d+)\s+first=([\d.]+)\s+curr=([\d.]+)\s+min=([\d.]+)\s+max=([\d.]+)\s+avg=([\d.]+)\s+std=([\d.]+)",
        text,
    )
    if distribution_lines:
        count, first, current, minimum, maximum, average, std = distribution_lines[-1]
        result.update({
            "count": int(count), "min_ms": float(minimum) / 1000.0,
            "max_ms": float(maximum) / 1000.0, "std_ms": float(std) / 1000.0,
        })
    memory = re.search(r"Peak memory footprint \(MB\):\s*init=([\d.]+)\s+overall=([\d.]+)", text)
    if memory:
        result["peak_memory_init_mb"] = float(memory.group(1))
        result["peak_memory_overall_mb"] = float(memory.group(2))
    # Newer benchmark_model builds report a delta from tool start and a monitored peak instead.
    delta = re.search(r"Memory footprint delta from the start of the tool \(MB\):\s*init=([\d.]+)\s+overall=([\d.]+)", text)
    if delta:
        result["memory_delta_init_mb"] = float(delta.group(1))
        result["memory_delta_overall_mb"] = float(delta.group(2))
    peak = re.search(r"Overall peak memory footprint \(MB\) via periodic monitoring:\s*([\d.]+)", text)
    if peak:
        result.setdefault("peak_memory_overall_mb", float(peak.group(1)))
    for key, pattern in (("memory_init_footprint_mb", r"Init footprint:\s*([\d.]+)\s*MB"),
                         ("memory_overall_footprint_mb", r"Overall footprint:\s*([\d.]+)\s*MB"),
                         ("peak_memory_overall_mb", r"Peak memory:\s*([\d.]+)\s*MB")):
        match = re.search(pattern, text)
        if match:
            result.setdefault(key, float(match.group(1)))
    return result


def prepare_device(device: str, benchmark_binary: Path, model: Path):
    remote_binary = "/data/local/tmp/benchmark_model"
    remote_model = f"/data/local/tmp/{model.name}"
    for local, remote in ((benchmark_binary, remote_binary), (model, remote_model)):
        result = _run(["adb", "-s", device, "push", str(local), remote])
        if result.returncode != 0:
            raise RuntimeError(result.stderr)
    _run(["adb", "-s", device, "shell", "chmod", "+x", remote_binary])
    return remote_binary, remote_model


def benchmark(
    device: str, remote_binary: str, remote_model: str, delegate: str,
    threads: int, warmup_runs: int, num_runs: int, repetitions: int, log_dir: Path,
    pin_mask: str | None = None,
) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    repetition_results = []
    temp_before = battery_temperature_c(device)
    for repetition in range(repetitions):
        # Optional CPU pinning (toybox taskset, hex mask) so that scheduling between big and little
        # cores does not vary between runs; applied only when the thread count fits the pinned cores.
        pin = ["taskset", pin_mask] if pin_mask and threads <= bin(int(pin_mask, 16)).count("1") else []
        command = [
            "adb", "-s", device, "shell", *pin, remote_binary,
            f"--graph={remote_model}", f"--num_threads={threads}",
            f"--warmup_runs={warmup_runs}", f"--num_runs={num_runs}",
            # min_secs=0 makes the run counts exact; by default benchmark_model keeps
            # running until a minimum duration, so the count would depend on speed.
            "--min_secs=0", "--warmup_min_secs=0",
            "--report_peak_memory_footprint=true",
        ]
        if delegate == "gpu":
            command.append("--use_gpu=true")
        elif delegate == "xnnpack":
            command.append("--use_xnnpack=true")
        elif delegate == "cpu":
            # Recent benchmark_model builds default --use_xnnpack to true, so
            # without this the "cpu" delegate would silently still run
            # through XNNPACK, invalidating a cpu-vs-xnnpack comparison.
            command.append("--use_xnnpack=false")
        result = _run(command)
        raw = result.stdout + "\n--- STDERR ---\n" + result.stderr
        parsed = parse_output(raw)
        if "inference_avg_ms" not in parsed:
            # adb occasionally returns no output at all (USB hiccup); no measurement was taken,
            # so the repetition is run once more and the failed attempt is kept in the log.
            first = raw
            result = _run(command)
            raw = (f"--- RETRY (first attempt returned no parseable result) ---\n{first}\n"
                   f"--- RETRY OUTPUT ---\n{result.stdout}\n--- STDERR ---\n{result.stderr}")
            parsed = parse_output(result.stdout + "\n" + result.stderr)
            parsed["retried"] = True
        (log_dir / f"{delegate}_t{threads}_rep{repetition:02d}.log").write_text(raw, encoding="utf-8")
        parsed.update({"repetition": repetition, "returncode": result.returncode})
        repetition_results.append(parsed)
    temp_after = battery_temperature_c(device)
    averages = [row["inference_avg_ms"] for row in repetition_results if "inference_avg_ms" in row]
    if len(averages) != repetitions:
        raise RuntimeError(f"Only {len(averages)}/{repetitions} benchmark repetitions parsed successfully")
    return {
        "delegate": delegate, "threads": threads,
        "cpu_mask": pin[1] if pin else None,
        "warmup_runs": warmup_runs, "num_runs": num_runs, "repetitions": repetitions,
        "inference_p50_ms": float(statistics.median(averages)),
        "inference_p90_ms": float(np.quantile(averages, 0.90)),
        "inference_mean_ms": float(statistics.mean(averages)),
        "inference_std_between_repetitions_ms": float(statistics.stdev(averages)) if len(averages) > 1 else 0.0,
        "temperature_before_c": temp_before, "temperature_after_c": temp_after,
        "repetition_results": repetition_results,
    }


def append_csv(path: Path, model_id: str, model: Path, device: dict, result: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id, "model_path": str(model), "model_size_kb": model.stat().st_size / 1024.0,
        "device_model": device["model"], "soc": device["soc"], "android_release": device["android_release"],
        **{k: result[k] for k in (
            "delegate", "threads", "warmup_runs", "num_runs", "repetitions",
            "inference_p50_ms", "inference_p90_ms", "inference_mean_ms",
            "inference_std_between_repetitions_ms", "temperature_before_c", "temperature_after_c",
        )},
    }
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tflite", required=True, type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--benchmark-binary", required=True, type=Path,
                        help="Android aarch64 benchmark_model binary built/downloaded from LiteRT")
    parser.add_argument("--delegates", nargs="+", choices=["cpu", "xnnpack", "gpu"], default=["xnnpack"])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--num-runs", type=int, default=50)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/export/android"))
    parser.add_argument("--pin-mask", help="Hex CPU mask for taskset (e.g. c0 = cpu6-7, the Cortex-A76 cores of the "
                        "MT6789); used for thread counts that fit the pinned cores, others run unpinned")
    parser.add_argument("--results-csv", type=Path, default=EXPORT.edge_results_csv,
                        help="Summary CSV that every run appends to (use a separate file for smoke tests)")
    args = parser.parse_args()

    device_id = check_device()
    metadata = device_metadata(device_id)
    remote_binary, remote_model = prepare_device(device_id, args.benchmark_binary, args.tflite)
    all_results = []
    for delegate in args.delegates:
        thread_options = [1] if delegate == "gpu" else args.threads
        for threads in thread_options:
            result = benchmark(
                device_id, remote_binary, remote_model, delegate, threads,
                args.warmup_runs, args.num_runs, args.repetitions,
                args.output_dir / args.model_id / "logs", args.pin_mask,
            )
            all_results.append(result)
            append_csv(args.results_csv, args.model_id, args.tflite, metadata, result)
    report = {"model_id": args.model_id, "model": str(args.tflite), "device": metadata, "benchmarks": all_results}
    report_path = args.output_dir / args.model_id / "android_benchmark.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
