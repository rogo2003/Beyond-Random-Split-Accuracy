"""Point the released manifests at your local copy of the datasets, and verify the images.

The manifests identify every image by its path relative to the dataset's root folder (`relative_path`)
and by the SHA-256 of its file bytes (`sha256`). The absolute `path` column is machine-specific; it is
not part of the manifest content hash, so rewriting it does not change any recorded digest.

  # show which root folder each manifest currently assumes
  python tools/relocate_manifests.py --show-roots

  # rewrite `path` for one dataset and check that every included image exists and matches its SHA-256
  python tools/relocate_manifests.py --dataset sri_lankan --root "D:/data/Sri Lankan Tea Leaf Dataset" --verify-sha256

  # strip machine-specific paths (used when building the replication package)
  python tools/relocate_manifests.py --portable

Every manifest of the dataset is rewritten: data/manifests, data/manifests_tau0 and, for the external
datasets, data/external_manifests and data/external_manifests_tau0. Files are rewritten in place;
use --manifest-root to work on a copy.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PureWindowsPath, PurePosixPath

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUBDIRS = ["manifests", "manifests_tau0", "external_manifests", "external_manifests_tau0"]
PORTABLE_PREFIX = "<DATASET_ROOT>"


def manifests(manifest_root: Path):
    for sub in SUBDIRS:
        yield from sorted((manifest_root / sub).glob("*.csv"))


def _norm(p: str) -> str:
    return PureWindowsPath(p).as_posix() if "\\" in p else p


def source_dataset(df: pd.DataFrame) -> pd.Series:
    """The dataset an image comes from: the prefix of its sample_id ('<dataset>:<hash>'). In cross-dataset
    manifests the dataset_key column names the pair, so it cannot be used for this."""
    return df["sample_id"].astype(str).str.split(":").str[0]


def current_root(df: pd.DataFrame) -> str:
    roots = set()
    for key, path, rel in zip(source_dataset(df), df["path"], df["relative_path"]):
        p, r = _norm(str(path)), _norm(str(rel))
        roots.add(f"{key}: " + (p[: -len(r)].rstrip("/") if p.endswith(r) else "<inconsistent>"))
    return "; ".join(sorted(roots))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest-root", type=Path, default=ROOT / "data")
    parser.add_argument("--dataset", help="Manifest stem, e.g. sri_lankan, tealeafbd, tea_leaf_disease, tea_sickness_kenya")
    parser.add_argument("--root", type=Path, help="Local root folder of that dataset")
    parser.add_argument("--show-roots", action="store_true")
    parser.add_argument("--portable", action="store_true", help=f"Replace every root by {PORTABLE_PREFIX}")
    parser.add_argument("--verify-sha256", action="store_true")
    args = parser.parse_args()

    if args.show_roots:
        for f in manifests(args.manifest_root):
            df = pd.read_csv(f, keep_default_na=False)
            print(f"{f.relative_to(args.manifest_root)}: {len(df)} rows; {current_root(df)}")
        return
    if not args.portable and (args.dataset is None or args.root is None):
        parser.error("give --dataset and --root, or --portable, or --show-roots")

    # Rows are matched by dataset_key, so manifests that mix datasets (cross-dataset files) are handled too.
    for f in manifests(args.manifest_root):
        df = pd.read_csv(f, keep_default_na=False)
        src = source_dataset(df)
        rows = df.index if args.portable else df.index[src == args.dataset]
        if not len(rows):
            continue
        if args.portable:
            df.loc[rows, "path"] = [f"{PORTABLE_PREFIX}/{k}/{_norm(str(r))}" for k, r in zip(src[rows], df.loc[rows, "relative_path"])]
            base = f"{PORTABLE_PREFIX}/<dataset>"
        else:
            base = args.root.resolve().as_posix()
            df.loc[rows, "path"] = [f"{base}/{_norm(str(r))}" for r in df.loc[rows, "relative_path"]]
        df.to_csv(f, index=False)
        msg = f"{f.relative_to(args.manifest_root)}: {len(rows)} paths -> {base}"
        if args.verify_sha256 and not args.portable:
            sub = df.loc[rows]
            inc = sub[sub["include"].astype(str).str.lower().isin({"true", "1", "yes"})] if "include" in sub else sub
            missing = [p for p in inc["path"] if not Path(p).exists()]
            bad = [p for p, s in zip(inc["path"], inc["sha256"]) if Path(p).exists() and sha256_of(Path(p)) != s]
            msg += f"; {len(inc)} included images: {len(missing)} missing, {len(bad)} with a different SHA-256"
            if missing:
                msg += f" (first missing: {missing[0]})"
            if bad:
                msg += f" (first mismatch: {bad[0]})"
        print(msg)


if __name__ == "__main__":
    main()
