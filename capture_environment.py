"""Capture the exact software and hardware environment for reproducibility."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _run(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except Exception:
        return None


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        # Reuse the manifest hashing routine rather than maintaining a second
        # copy of the same chunked-read loop. Imported lazily and guarded so
        # this diagnostic tool still runs (and reports the failure) even when
        # `data`'s heavier dependencies (torch/torchvision) are broken or
        # missing, which is exactly the situation it may be used to debug.
        from data import sha256_file
        return sha256_file(path)
    except Exception:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()


def capture(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    freeze = _run([sys.executable, "-m", "pip", "freeze"]) or ""
    (output_dir / "requirements-lock.txt").write_text(freeze + ("\n" if freeze else ""), encoding="utf-8")

    try:
        import torch
        torch_info = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "gpu_count": torch.cuda.device_count(),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    except Exception as exc:
        torch_info = {"error": f"{exc.__class__.__name__}: {exc}"}

    requirements = Path("requirements.txt")
    record = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "hostname": platform.node(),
        "cpu_count": os.cpu_count(),
        "torch": torch_info,
        "nvidia_smi": _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "git_commit": _run(["git", "rev-parse", "HEAD"]),
        "git_status": _run(["git", "status", "--porcelain"]),
        "requirements_sha256": _sha256(requirements),
        "requirements_lock_sha256": _sha256(output_dir / "requirements-lock.txt"),
    }
    output = output_dir / "environment.json"
    output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("runs/environment"))
    args = parser.parse_args()
    print(json.dumps(capture(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
