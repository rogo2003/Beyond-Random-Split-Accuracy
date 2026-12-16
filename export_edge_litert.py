"""Windows entry point for the LiteRT export (export_litert.py runs inside WSL).

Prepares the calibration and parity images from the manifest with the project's own
evaluation preprocessing, then runs export_litert.py in the WSL environment where
litert-torch is installed (setup: see tools/android/PROVENANCE.txt and the README note).

    .venv\\Scripts\\python.exe export_edge_litert.py --checkpoint runs\\<ds>\\final\\<model>\\seed_<s>.pt \\
        --manifest data\\manifests\\<ds>.csv

Outputs go to runs/export/<model_id>/seed_<s>/ (see export_litert.py).
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

from config import EXPORT
from data import get_calibration_images
from model_spec import ModelSpec

ROOT = Path(__file__).resolve().parent


def to_wsl(path: Path) -> str:
    """C:\\a\\b -> /mnt/c/a/b (WSL's default mount of Windows drives)."""
    resolved = Path(path).resolve()
    drive = resolved.drive.rstrip(":").lower()
    return f"/mnt/{drive}/" + "/".join(resolved.parts[1:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=EXPORT.output_dir)
    parser.add_argument("--distro", default="Ubuntu")
    parser.add_argument("--wsl-env", default="~/litert_env", help="Python venv inside WSL with litert-torch")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    spec = ModelSpec.from_dict(checkpoint["model_spec"])
    run_dir = (args.output_dir / spec.model_id() / f"seed_{checkpoint['seed']}").resolve()
    arrays = run_dir / "arrays"
    arrays.mkdir(parents=True, exist_ok=True)
    # Same images as everywhere else: calibration seed 0, parity seed 77 (validation split).
    for name, n, seed in (("calibration", EXPORT.calibration_images, 0), ("parity", EXPORT.parity_images, 77)):
        images = np.concatenate(list(get_calibration_images(args.manifest, spec.resolution, n, seed=seed)))
        np.save(arrays / f"{name}_nchw.npy", images.astype(np.float32))

    command = (f"source {args.wsl_env}/bin/activate && python '{to_wsl(ROOT / 'export_litert.py')}' "
               f"--checkpoint '{to_wsl(args.checkpoint)}' --calibration '{to_wsl(arrays / 'calibration_nchw.npy')}' "
               f"--parity '{to_wsl(arrays / 'parity_nchw.npy')}' --output-dir '{to_wsl(run_dir)}'")
    result = subprocess.run(["wsl", "-d", args.distro, "--", "bash", "-lc", command],
                            capture_output=True, encoding="utf-8", errors="replace")
    (run_dir / "export_litert.log").write_text(result.stdout + "\n--- STDERR ---\n" + result.stderr, encoding="utf-8")
    print(result.stdout)
    if result.returncode != 0:
        raise SystemExit(f"export_litert.py failed in WSL; see {run_dir / 'export_litert.log'}")


if __name__ == "__main__":
    main()
