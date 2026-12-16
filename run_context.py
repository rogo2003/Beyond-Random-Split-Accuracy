"""Reproducibility metadata captured for every experiment."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from config import snapshot


def _safe_version(module_name: str) -> str:
    try:
        module = __import__(module_name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception as exc:  # optional dependencies may be absent
        return f"unavailable: {exc.__class__.__name__}"


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "not-a-git-checkout"


def capture(extra: Dict[str, Any] | None = None) -> dict:
    context = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_commit": git_commit(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "versions": {name: _safe_version(name) for name in (
            "torch", "torchvision", "timm", "numpy", "pandas", "sklearn",
            "scipy", "pymoo", "tensorflow", "onnxruntime",
        )},
        "config": snapshot(),
    }
    if extra:
        context["extra"] = extra
    return context


def write(path: Path, extra: Dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(capture(extra), indent=2, default=str), encoding="utf-8")
    return path
