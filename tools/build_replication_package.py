"""Build the replication package for deposit (e.g. Zenodo) next to the project folder.

Output: <project>/../tea_leaf_replication_package/
  README.md, LICENSE, LICENSE-DATA.md, CITATION.cff   (from replication/ in this project)
  SHA256SUMS.txt                                       (one line per archive)
  01_code.zip              pipeline, tools, tests, configs, run scripts, pinned environments,
                           the table of published results (literature/published_results_same_datasets.csv)
  02_paper.zip             only with --with-paper: manuscript and supplement sources + PDFs, generated
                           tables, figures (not deposited before publication)
  03_manifests.zip         split manifests (portable paths), augmentation and duplicate link tables
  04_results_final.zip     final-manifest (tau* = 8) run records, predictions, statistics and audits
  05_results_initial.zip   initial-manifest (tau = 0) run records and audits (reference only)
  06_edge_exports.zip      LiteRT/ONNX exports, parity and quantization audits, phone sessions
  07_models_final_<ds>.zip trained PyTorch checkpoints, final manifests (one archive per dataset)
  08_models_final_sanity.zip  random-label models of the sanity checks
  09_models_initial_<ds>.zip  trained checkpoints, initial manifests
  10_models_baseline_tuning.zip  tuned-baseline checkpoints (baseline tuning sensitivity, Nov 2026)

Excluded on purpose (see README): raw images and anything that renders them (TLD has no stated licence;
all three study datasets are available from their original repositories), third-party binaries and
models (LiteRT benchmark tool, SSCD descriptor), intermediate conversion arrays (*.npy, regenerable), cached reference-model embeddings (regenerable),
backups and superseded or invalid analysis folders, working notes and notebooks, copyrighted literature,
the cover-letter generator.

Usage:  python tools/build_replication_package.py [--out DIR] [--only 01_code 03_manifests ...] [--with-paper]
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
STORE_EXT = {".pt", ".pth", ".tflite", ".onnx", ".npz", ".zip", ".pdf", ".png", ".jpg"}  # already compressed
ALWAYS_SKIP = ["*/__pycache__/*", "*.pyc", "*/.pytest_cache/*", "*.bak", "*_before_*", "*/_backup*", "*/_before_*",
               "*INVALID*", "*/backup_*", "*.before_*"]
NOT_CODE = {"generate_cover_letter.py", "build_submission.py"}  # submission material, not part of the analysis


def files_under(rel_dir: str, include=("*",), exclude=()) -> list[Path]:
    base = ROOT / rel_dir
    if base.is_file():
        return [base]
    out = []
    for p in base.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if any(fnmatch.fnmatch("/" + rel, pat) or fnmatch.fnmatch(rel, pat) for pat in list(ALWAYS_SKIP) + list(exclude)):
            continue
        if any(fnmatch.fnmatch(p.name, pat) for pat in include):
            out.append(p)
    return sorted(out)


def no_images(paths, keep_dirs=("/figures/",)):
    """Drop images (they may render dataset photographs) except generated plots under figures/."""
    return [p for p in paths if p.suffix.lower() not in IMAGE_EXT or any(k in "/" + p.relative_to(ROOT).as_posix() for k in keep_dirs)]


def write_zip(zip_path: Path, top: str, members: list[tuple[str, Path | bytes]]) -> tuple[int, int]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    n, size = 0, 0
    with zipfile.ZipFile(zip_path, "w", allowZip64=True) as z:
        for arc, src in members:
            arc = f"{top}/{arc}"
            if isinstance(src, bytes):
                z.writestr(arc, src, compress_type=zipfile.ZIP_DEFLATED)
                size += len(src)
            else:
                method = zipfile.ZIP_STORED if src.suffix.lower() in STORE_EXT else zipfile.ZIP_DEFLATED
                z.write(src, arc, compress_type=method)
                size += src.stat().st_size
            n += 1
    return n, size


def rel(paths, strip=""):
    return [(p.relative_to(ROOT / strip).as_posix() if strip else p.relative_to(ROOT).as_posix(), p) for p in paths]


# ------------------------------------------------------------------ archive contents
def code_members():
    top_py = [p for p in sorted(ROOT.glob("*.py"))
              if not fnmatch.fnmatch(p.name, "*_before_*") and p.name not in NOT_CODE]
    scripts = sorted(list(ROOT.glob("run_*.sh")) + list(ROOT.glob("*.bat")) + list(ROOT.glob("*.ps1")))
    m = rel(top_py + scripts + [ROOT / "requirements.txt"])
    m += rel(files_under("tools", include=("*.py",)))
    m += rel(files_under("tests", include=("*.py",)))
    m += rel(files_under("configs"))
    m += rel([ROOT / "tools" / "android" / "PROVENANCE.txt"])
    for name in ("requirements-lock.txt", "requirements-litert-wsl.txt"):
        m.append((name, ROOT / "replication" / name))
    m += rel([ROOT / "literature" / "published_results_same_datasets.csv"])  # input of tools/make_paper_results.py
    return m


def paper_members():
    # The current manuscript (revised 21 Oct 2026, with co-authors); tea.tex / supplement.tex are the superseded drafts.
    m = rel([ROOT / f for f in ("tea_revised.tex", "supplement_revised.tex", "tea_revised.pdf", "supplement_revised.pdf",
                                "highlights.txt")])
    m += rel(files_under("tables", include=("*.tex",)))
    m += rel(files_under("figures", exclude=("*/old_*",)))
    m += rel([ROOT / "literature" / "published_results_same_datasets.csv"])
    return m


def manifest_members(tmp: Path):
    """Copies of all manifests with machine-specific paths replaced (tools/relocate_manifests.py --portable)."""
    for sub in ("manifests", "manifests_tau0", "external_manifests", "external_manifests_tau0", "metadata"):
        shutil.copytree(ROOT / "data" / sub, tmp / sub, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([sys.executable, str(ROOT / "tools" / "relocate_manifests.py"), "--manifest-root", str(tmp), "--portable"],
                   check=True, stdout=subprocess.DEVNULL)
    m = [(f"data/{p.relative_to(tmp).as_posix()}", p) for p in sorted(tmp.rglob("*")) if p.is_file()]
    m += rel(files_under("configs", include=("duplicate_links*.csv",)))
    return m


def results_final_members():
    paths = []
    for ds in DATASETS:
        paths += files_under(f"runs/{ds}", exclude=("*.pt", "*.pth", "*.npy"))
    paths += files_under("runs/data_audit") if (ROOT / "runs" / "data_audit").exists() else []
    for d in ("audits/tau8", "audits/embedding_duplicate_audit", "audits/embedding_pairs", "audits/second_review",
              "audits/tau_sensitivity", "audits/latency", "audits/transfer_selection"):
        if (ROOT / d).exists():
            paths += files_under(d, exclude=("*.pt", "*.pth", "*.onnx", "*.npy", "*/reference_models/features/*"))
    return rel(no_images(paths))


def results_initial_members():
    paths = files_under("runs_tau0", exclude=("*.pt", "*.pth", "*.npy"))
    for d in ("audits/tau0", "audits/tau0_tld_reselected"):
        if (ROOT / d).exists():
            paths += files_under(d, exclude=("*.pt", "*.pth", "*.onnx", "*.npy"))
    return rel(no_images(paths))


def edge_members():
    return rel(no_images(files_under("runs/export", exclude=("*/arrays/*", "*.npy"))))


def models_final_members(ds):
    return rel(files_under(f"runs/{ds}", include=("*.pt", "*.pth")))


def models_sanity_members():
    return rel(files_under("audits/tau8/sanity", include=("*.pt",)))


def models_initial_members(ds):
    return rel(files_under(f"runs_tau0/{ds}", include=("*.pt", "*.pth")))


def models_baseline_tuning_members():
    return rel(files_under("audits/tau8/baseline_tuning/full_runs", include=("*.pt",)))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT.parent / "tea_leaf_replication_package")
    parser.add_argument("--only", nargs="*", help="Archive name stems to (re)build, e.g. 01_code 03_manifests")
    parser.add_argument("--with-paper", action="store_true",
                        help="also build 02_paper.zip (manuscript sources and PDFs); off until the article is published")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp_manifests"
    shutil.rmtree(tmp, ignore_errors=True)

    archives = {"01_code": lambda: code_members()}
    if args.with_paper:
        archives["02_paper"] = lambda: paper_members()
    else:
        (out / "02_paper.zip").unlink(missing_ok=True)  # never leave a stale manuscript archive in the deposit
    archives.update({"03_manifests": lambda: manifest_members(tmp),
                "04_results_final": results_final_members, "05_results_initial": results_initial_members,
                "06_edge_exports": edge_members})
    for ds in DATASETS:
        archives[f"07_models_final_{ds}"] = (lambda d=ds: models_final_members(d))
    archives["08_models_final_sanity"] = models_sanity_members
    for ds in DATASETS:
        archives[f"09_models_initial_{ds}"] = (lambda d=ds: models_initial_members(d))
    archives["10_models_baseline_tuning"] = models_baseline_tuning_members

    for name, members in archives.items():
        if args.only and name not in args.only:
            continue
        m = members()
        n, size = write_zip(out / f"{name}.zip", name, m)
        print(f"{name}.zip: {n} files, {size / 1e9:.2f} GB uncompressed")
    shutil.rmtree(tmp, ignore_errors=True)

    for doc in ("README.md", "LICENSE", "LICENSE-DATA.md", "CITATION.cff"):
        shutil.copy2(ROOT / "replication" / doc, out / doc)
    sums = [f"{sha256(z)}  {z.name}" for z in sorted(out.glob("*.zip"))]
    # LF line endings: `sha256sum -c` (Linux/macOS) rejects file names ending in \r
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    total = sum(z.stat().st_size for z in out.glob("*.zip"))
    print(f"package: {out} ({len(sums)} archives, {total / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
