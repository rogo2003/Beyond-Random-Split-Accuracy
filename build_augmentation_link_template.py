"""Create a human-review template linking augmented images to raw originals.

The generated CSV is not trusted automatically. Review every row, correct the
``original_image_id`` where needed, and set ``approved`` to true before passing
it to ``data.py prepare --metadata``.
"""
from __future__ import annotations

import argparse
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from data import canonical_stem


def build(raw_dir: Path, augmented_dir: Path, output: Path) -> pd.DataFrame:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    raw_images = [path for path in raw_dir.rglob("*") if path.is_file() and path.suffix.lower() in extensions]
    augmented = [path for path in augmented_dir.rglob("*") if path.is_file() and path.suffix.lower() in extensions]
    if not augmented:
        raise ValueError(f"No augmented images found under {augmented_dir}; check the --augmented-dir path.")
    raw_by_label = {}
    for path in raw_images:
        raw_by_label.setdefault(path.parent.name.lower(), []).append(path)
    # Computed once per raw image instead of once per (augmented, raw
    # candidate) pair -- the fallback to the full raw_images list below can
    # make that O(len(augmented) * len(raw_images)) otherwise.
    raw_stems = {path: canonical_stem(path) for path in raw_images}
    rows = []
    for path in augmented:
        candidates = raw_by_label.get(path.parent.name.lower(), raw_images)
        aug_stem = canonical_stem(path)
        ranked = sorted(
            ((SequenceMatcher(None, aug_stem, raw_stems[candidate]).ratio(), candidate) for candidate in candidates),
            key=lambda item: item[0], reverse=True,
        )
        score, candidate = ranked[0] if ranked else (0.0, None)
        rows.append({
            "filename": path.name,
            "relative_path": path.relative_to(augmented_dir).as_posix(),
            "original_image_id": candidate.stem if candidate else "",
            "candidate_raw_path": candidate.relative_to(raw_dir).as_posix() if candidate else "",
            "similarity": score,
            "approved": False,
        })
    frame = pd.DataFrame(rows).sort_values(["similarity", "relative_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--augmented-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    frame = build(args.raw_dir, args.augmented_dir, args.output)
    print(f"Wrote {len(frame)} rows to {args.output}. Review and approve before use.")


if __name__ == "__main__":
    main()
