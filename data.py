"""Immutable, leakage-controlled dataset preparation and loading.

Publication protocol
--------------------
* Every experiment reads an immutable CSV manifest, not a mutable folder tree.
* Splits are assigned at ``group_id`` level.
* Exact and near duplicates are clustered before split assignment.
* For the Sri Lankan dataset, offline augmentations are admitted only when the
  linked original belongs to the training split. Validation and test are raw.
* Every evaluated item carries a stable ``sample_id`` so paired statistical
  tests can verify identical test membership and ordering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
from torchvision import transforms

from config import DATA
from dataset_exclusions import exclusion_reason
from duplicate_links import apply_links, load_links
from dataset_registry import DatasetSpec, get_spec

REQUIRED_MANIFEST_COLUMNS = {
    "sample_id", "dataset_key", "path", "relative_path", "label",
    "label_idx", "is_augmented", "original_id", "group_id", "sha256",
    "dhash64", "split", "include", "excluded_reason",
}


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def normalize_name(value: str) -> str:
    value = str(value).strip().lower().replace("&", " and ")
    value = re.sub(r"[_\-]+", " ", value)
    value = re.sub(r"[^a-z0-9 ]+", "", value)
    return re.sub(r"\s+", " ", value).strip()


def canonical_stem(path: Path) -> str:
    stem = normalize_name(path.stem)
    # Common augmentation suffixes. This is deliberately conservative.
    stem = re.sub(
        r"\b(?:aug(?:mented)?|rotation|rot|flip|flipped|bright|brightness|"
        r"contrast|scale|scaled|crop|cropped|zoom|shear|transformed)\b.*$",
        "", stem,
    ).strip()
    stem = re.sub(r"\s(?:copy|variant)\s*\d*$", "", stem).strip()
    return stem or normalize_name(path.stem)


def looks_augmented(path: Path) -> bool:
    text = " ".join(normalize_name(part) for part in path.parts[-4:])
    return bool(re.search(
        r"\b(?:aug|augmented|rotation|rotated|flip|flipped|brightness|contrast|"
        r"scaled|crop|cropped|zoom|shear|transform|variant)\b", text
    ))


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Columns that define the experiment's data identity. Absolute `path`, image
# dimensions, and link-method bookkeeping are deliberately excluded so the hash
# is stable when the same dataset is mounted at a different location (e.g.
# trained on Kaggle, test-evaluated locally).
MANIFEST_IDENTITY_COLUMNS = (
    "sample_id", "dataset_key", "relative_path", "label", "label_idx",
    "is_augmented", "original_id", "group_id", "sha256", "dhash64",
    "split", "include",
)


def manifest_content_hash(manifest: "pd.DataFrame") -> str:
    """Path-independent SHA-256 over the split-relevant manifest content.

    Booleans are normalized to 0/1 so the digest is identical whether computed
    from an in-memory frame at preparation time or from a re-loaded CSV at
    evaluation time.
    """
    frame = manifest.copy()
    for column in ("is_augmented", "include"):
        if column in frame:
            frame[column] = (
                frame[column].astype(str).str.lower().isin({"true", "1", "yes"}).astype(int)
            )
    columns = [c for c in MANIFEST_IDENTITY_COLUMNS if c in frame.columns]
    canonical = frame[columns].sort_values("sample_id").to_csv(index=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def manifest_content_hash_from_path(path: Path) -> str:
    return manifest_content_hash(load_manifest(Path(path), verify_paths=False))


def dhash64(path: Path) -> int:
    """Difference hash, represented as an unsigned integer (256 bits despite the name)."""
    value, _size = dhash64_and_size(path)
    return value


def dhash64_and_size(path: Path) -> Tuple[int, Tuple[int, int]]:
    """Difference hash and the original (width, height), from one decode.

    Downsampled to 17x16 (256 bits) rather than the classic dhash 9x8 (64
    bits): on a real dataset of uniformly-composed photos (single leaf,
    similar framing, blurred/light background), 64 bits of coarse gradient
    structure produced confirmed exact-hash collisions between genuinely
    different, differently-labeled leaves. The larger downsample gives the
    hash enough resolution to discriminate them while still matching (or
    landing within a small Hamming distance of) truly near-duplicate images.
    """
    with Image.open(path) as image:
        size = image.size
        gray = image.convert("L").resize((17, 16), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bit)
    return int(value), size


def hamming64(a: int, b: int) -> int:
    return int((int(a) ^ int(b)).bit_count())


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


class BKTree:
    """Small BK-tree for exact Hamming-radius lookup on 64-bit hashes."""
    def __init__(self):
        self.root = None

    def add(self, value: int, index: int) -> None:
        node = (int(value), index, {})
        if self.root is None:
            self.root = node
            return
        current = self.root
        while True:
            distance = hamming64(value, current[0])
            child = current[2].get(distance)
            if child is None:
                current[2][distance] = node
                return
            current = child

    def query(self, value: int, radius: int) -> List[int]:
        if self.root is None:
            return []
        found: List[int] = []
        stack = [self.root]
        while stack:
            current = stack.pop()
            distance = hamming64(value, current[0])
            if distance <= radius:
                found.append(current[1])
            lo, hi = distance - radius, distance + radius
            stack.extend(child for edge, child in current[2].items() if lo <= edge <= hi)
        return found


def _read_metadata(path: Optional[Path]) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".json", ".jsonl"}:
        return pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported metadata format: {path.suffix}")


def _find_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    normalized = {normalize_name(col): col for col in df.columns}
    for candidate in candidates:
        if normalize_name(candidate) in normalized:
            return normalized[normalize_name(candidate)]
    return None


def _metadata_parent_map(metadata: pd.DataFrame) -> Dict[str, str]:
    if metadata.empty:
        return {}
    path_col = _find_column(metadata, (
        "path", "filepath", "file path", "filename", "file name", "image", "image name",
    ))
    parent_col = _find_column(metadata, (
        "original_image_id", "original id", "original_id", "base image", "source image",
        "parent image", "raw image", "base_image_id",
    ))
    if path_col is None or parent_col is None:
        return {}
    approved_col = _find_column(metadata, ("approved", "verified", "reviewed"))
    selected = metadata.copy()
    if approved_col is not None:
        selected = selected[selected[approved_col].astype(str).str.lower().isin({"true", "1", "yes", "y"})]
    mapping: Dict[str, str] = {}
    for _, row in selected[[path_col, parent_col]].dropna().iterrows():
        key = str(row[path_col]).replace("\\", "/").lower()
        value = normalize_name(Path(str(row[parent_col])).stem)
        mapping[key] = value
        mapping[Path(key).name] = value
        mapping[Path(key).stem] = value
    return mapping


def _resolve_scan_roots(spec: DatasetSpec, root: Path) -> List[Tuple[Path, bool]]:
    roots: List[Tuple[Path, bool]] = []
    if spec.raw_subdir and (root / spec.raw_subdir).exists():
        roots.append((root / spec.raw_subdir, False))
    if spec.augmented_subdir and (root / spec.augmented_subdir).exists():
        roots.append((root / spec.augmented_subdir, True))
    if not roots:
        roots.append((root, False))
    return roots


def _infer_label(path: Path, scan_root: Path, spec: DatasetSpec) -> str:
    rel = path.relative_to(scan_root)
    parents = list(rel.parts[:-1])
    generic = {normalize_name(x) for x in spec.generic_folders}
    # `label` below is already normalize_name()'d, so class_aliases keys must
    # be looked up in that same normalized form regardless of how they were
    # spelled in the registry (e.g. "algal_leaf_spot" vs "algal leaf spot") --
    # otherwise a registry entry whose keys use a different separator style
    # silently never matches anything.
    aliases = {normalize_name(key): value for key, value in spec.class_aliases.items()}
    for part in reversed(parents):
        label = normalize_name(part)
        # Some dataset releases number their class folders (e.g. teaLeafBD's
        # "1. Tea algal leaf spot", "7. Healthy leaf"). Strip a leading
        # list-number so the class name and any class_aliases entry still
        # match. Scoped to this folder-label path only, not normalize_name
        # itself, which also drives filename-stem comparisons for
        # augmentation/duplicate linking where leading digits are meaningful
        # and must not be stripped.
        label = re.sub(r"^\d+\s+", "", label)
        if label and label not in generic:
            return normalize_name(aliases.get(label, label))
    raise ValueError(f"Could not infer a class folder for {path}")


def _discover_records(
    spec: DatasetSpec,
    root: Path,
    metadata_path: Optional[Path],
    allow_heuristic_augmentation_linking: bool,
) -> Tuple[pd.DataFrame, List[dict]]:
    metadata = _read_metadata(metadata_path)
    parent_map = _metadata_parent_map(metadata)
    records: List[dict] = []
    errors: List[dict] = []
    extensions = set(DATA.image_extensions)

    for scan_root, is_augmented in _resolve_scan_roots(spec, root):
        for path in sorted(p for p in scan_root.rglob("*") if p.is_file() and p.suffix.lower() in extensions):
            try:
                with Image.open(path) as image:
                    image.verify()
                label = _infer_label(path, scan_root, spec)
                rel = path.relative_to(root).as_posix()
                # The filename heuristic only runs for datasets that actually
                # ship offline augmentations. On plain ImageFolder datasets it
                # is disabled so a legitimate raw photo whose name happens to
                # contain a word like "rotated"/"crop"/"scaled" is not
                # misclassified as an augmentation (which would otherwise abort
                # the whole manifest under require_augmented_parent_link).
                heuristic_flag = (
                    not is_augmented
                    and spec.has_offline_augmentation
                    and looks_augmented(path.relative_to(root))
                )
                detected_augmented = bool(is_augmented or heuristic_flag)
                augmentation_detection = (
                    "subdir" if is_augmented else ("filename_heuristic" if heuristic_flag else "none")
                )
                lookup_keys = (rel.lower(), path.name.lower(), path.stem.lower())
                linked = next((parent_map[k] for k in lookup_keys if k in parent_map), None)
                if detected_augmented:
                    if linked:
                        original_id = linked
                        link_method = "metadata"
                    elif allow_heuristic_augmentation_linking:
                        original_id = canonical_stem(path)
                        link_method = "filename_heuristic"
                    else:
                        original_id = ""
                        link_method = "unlinked"
                else:
                    original_id = linked or canonical_stem(path)
                    link_method = "metadata" if linked else "raw_filename"

                digest = sha256_file(path)
                dhash_value, (width, height) = dhash64_and_size(path)
                records.append({
                    "dataset_key": spec.key,
                    "path": str(path.resolve()),
                    "relative_path": rel,
                    "label": label,
                    "is_augmented": bool(detected_augmented),
                    "original_id": original_id,
                    "augmentation_link_method": link_method,
                    "augmentation_detection": augmentation_detection,
                    "sha256": digest,
                    "dhash64": str(dhash_value),
                    "width": width,
                    "height": height,
                })
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                errors.append({"path": str(path), "error": f"{exc.__class__.__name__}: {exc}"})

    if not records:
        raise RuntimeError(f"No valid images found under {root}")
    return pd.DataFrame(records), errors


def _cluster_duplicates(df: pd.DataFrame, hamming_threshold: int,
                        links: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, List[dict]]:
    df = df.reset_index(drop=True).copy()
    union = UnionFind(len(df))
    conflicts: List[dict] = []

    # The declared original identity is the strongest grouping signal.
    for (_, original_id), indices in df[df["original_id"] != ""].groupby(["label", "original_id"]).groups.items():
        indices = list(indices)
        for idx in indices[1:]:
            union.union(indices[0], idx)

    for digest, group in df.groupby("sha256"):
        indices = list(group.index)
        labels = sorted(group["label"].unique())
        if len(labels) > 1:
            conflicts.append({"type": "exact_cross_class", "sha256": digest, "labels": labels,
                              "paths": group["relative_path"].tolist()})
        for idx in indices[1:]:
            union.union(indices[0], idx)

    # Near-duplicate matching is performed globally across all dataset samples.
    # Grouping near-duplicates together prevents split leakage even if label conflicts exist.
    global_tree = BKTree()
    for idx in df.index:
        value = int(df.at[idx, "dhash64"])
        for other in global_tree.query(value, hamming_threshold):
            union.union(idx, other)
            if df.at[idx, "label"] != df.at[other, "label"] and df.at[idx, "sha256"] != df.at[other, "sha256"]:
                conflicts.append({
                    "type": "near_cross_class",
                    "hamming_distance": hamming64(value, int(df.at[other, "dhash64"])),
                    "labels": [df.at[other, "label"], df.at[idx, "label"]],
                    "paths": [df.at[other, "relative_path"], df.at[idx, "relative_path"]],
                })
        global_tree.add(value, idx)

    # Rule (iv): visually verified duplicate pairs. Cross-label links are not
    # merged; they come back as conflicts and both images are excluded.
    if links is not None and not links.empty:
        conflicts.extend(apply_links(df, links, union))

    roots = [union.find(i) for i in range(len(df))]
    root_to_members: Dict[int, List[int]] = defaultdict(list)
    for idx, root in enumerate(roots):
        root_to_members[root].append(idx)
    root_to_gid = {
        root: f"{df.iloc[members[0]]['dataset_key']}:{hashlib.sha1('|'.join(sorted(df.iloc[members]['sha256'])).encode()).hexdigest()[:16]}"
        for root, members in root_to_members.items()
    }
    df["group_id"] = [root_to_gid[root] for root in roots]
    return df, conflicts


def _split_groups(df: pd.DataFrame, seed: int, val_fraction: float, test_fraction: float) -> Dict[str, str]:
    raw = df[~df["is_augmented"]]

    # A raw duplicate/near-duplicate group must belong to exactly one class for
    # per-class group counting and split ratios to be meaningful. When
    # strict_cross_class_duplicates is False, prepare_manifest tolerates
    # cross-class duplicate conflicts (they are recorded, not raised) so that a
    # coincidental perceptual-hash match between genuinely different classes
    # does not block manifest preparation. But collapsing such a group to a
    # single label here (instead of raising) would silently drop it from the
    # other class's independent-group count and skew that class's train/val/
    # test ratios away from the configured fractions. Refuse instead, and point
    # at the existing conflict-resolution path.
    label_counts = raw.groupby("group_id")["label"].nunique()
    conflicted_ids = label_counts[label_counts > 1].index
    if len(conflicted_ids):
        examples = (
            raw[raw["group_id"].isin(conflicted_ids)]
            .groupby("group_id")["relative_path"].apply(list).head(5).to_dict()
        )
        raise ValueError(
            f"{len(conflicted_ids)} duplicate group(s) span more than one class "
            "(a raw image was matched as an exact/near duplicate of a "
            "differently-labeled raw image). Group-based stratified splitting "
            "cannot proceed while this is unresolved, since it would corrupt "
            "per-class independent-group counts and split ratios. Set "
            "DATA.strict_cross_class_duplicates=True to get a full conflict "
            f"report and resolve the labels before re-running. Examples: {examples}"
        )

    group_table = (
        raw
        .groupby("group_id")
        .agg(label=("label", "first"), raw_images=("path", "size"))
        .reset_index()
    )
    if group_table.empty:
        raise ValueError("No raw images are available for split construction.")

    assignments: Dict[str, str] = {}
    rng = random.Random(seed)
    for label, class_groups in group_table.groupby("label"):
        ids = class_groups["group_id"].tolist()
        rng.shuffle(ids)
        n = len(ids)
        if n < 3:
            raise ValueError(f"Class {label!r} has only {n} independent groups; at least 3 are required.")
        n_test = max(1, int(round(n * test_fraction)))
        n_val = max(1, int(round(n * val_fraction)))
        while n_test + n_val >= n:
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                raise ValueError(f"Class {label!r} cannot support train/val/test grouping.")
        for gid in ids[:n_test]:
            assignments[gid] = "test"
        for gid in ids[n_test:n_test + n_val]:
            assignments[gid] = "val"
        for gid in ids[n_test + n_val:]:
            assignments[gid] = "train"
    return assignments


def prepare_manifest(
    dataset_key: str,
    root: Path,
    output_csv: Path,
    metadata_path: Optional[Path] = None,
    allow_heuristic_augmentation_linking: bool = False,
    seed: int = DATA.split_seed,
    duplicate_links_csv: Optional[Path] = None,
) -> Tuple[Path, Path]:
    spec = get_spec(dataset_key, Path(root))
    root = Path(root).resolve()
    if not root.exists():
        raise FileNotFoundError(root)

    df, invalid_images = _discover_records(
        spec, root, metadata_path, allow_heuristic_augmentation_linking
    )
    if spec.expected_classes is not None and df["label"].nunique() != spec.expected_classes:
        observed = sorted(df["label"].unique())
        raise ValueError(
            f"{spec.display_name} expected {spec.expected_classes} classes but found "
            f"{len(observed)}: {observed}. Check --root and class folders."
        )

    raw_keys = set(zip(df.loc[~df["is_augmented"], "label"], df.loc[~df["is_augmented"], "original_id"]))
    linked_aug = df[df["is_augmented"] & (df["original_id"] != "")]
    orphan_aug = linked_aug[
        ~linked_aug.apply(lambda row: (row["label"], row["original_id"]) in raw_keys, axis=1)
    ]
    if not orphan_aug.empty:
        examples = orphan_aug[["relative_path", "label", "original_id"]].head(10).to_dict(orient="records")
        raise ValueError(
            f"{len(orphan_aug)} augmented images link to no discovered raw original. "
            f"Correct the metadata/link template. Examples: {examples}"
        )

    unlinked_aug = df[df["is_augmented"] & (df["original_id"] == "")]
    if DATA.require_augmented_parent_link and not unlinked_aug.empty:
        examples = unlinked_aug["relative_path"].head(10).tolist()
        raise ValueError(
            f"{len(unlinked_aug)} augmented images have no original-image link. "
            "Provide metadata with filename/path and original_image_id, or explicitly "
            "enable heuristic linking after manually auditing it. Examples: " + str(examples)
        )

    # Dataset exclusion rules (dataset_exclusions.py), e.g. undeclared Keras
    # augmentation copies in Tea_Leaf_Disease. Excluded rows never enter a group
    # or a split; they are kept in the manifest with include=False for audit.
    reasons = df["relative_path"].map(lambda p: exclusion_reason(dataset_key, p))
    excluded_rows = df[reasons != ""].copy()
    excluded_rows["excluded_reason"] = reasons[reasons != ""]
    df = df[reasons == ""].reset_index(drop=True)

    # Links apply only when a table is passed explicitly (the `prepare` CLI passes
    # DATA.duplicate_links_csv by default); a stale link table raises in apply_links.
    links_path = _workspace_path(duplicate_links_csv) if duplicate_links_csv else None
    links = load_links(links_path, dataset=dataset_key) if links_path else load_links(Path("__none__"))
    df, duplicate_conflicts = _cluster_duplicates(df, DATA.near_duplicate_hamming, links)
    verified_conflicts = {p for c in duplicate_conflicts if c["type"] == "verified_cross_class"
                          for p in c["paths"]}
    if verified_conflicts:
        conflict_rows = df[df["relative_path"].isin(verified_conflicts)].copy()
        conflict_rows["excluded_reason"] = "verified_cross_class_duplicate"
        excluded_rows = pd.concat([excluded_rows, conflict_rows], ignore_index=True)
        df = df[~df["relative_path"].isin(verified_conflicts)].reset_index(drop=True)
    if duplicate_conflicts and DATA.strict_cross_class_duplicates:
        report = Path(output_csv).with_suffix(".duplicate_conflicts.json")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(duplicate_conflicts, indent=2), encoding="utf-8")
        exact_count = sum(item["type"] == "exact_cross_class" for item in duplicate_conflicts)
        near_count = sum(item["type"] == "near_cross_class" for item in duplicate_conflicts)
        raise ValueError(
            f"Cross-class duplicate conflicts were detected ({exact_count} exact, "
            f"{near_count} near). Resolve labels before splitting. Report: {report}. "
            "The manifest was not created."
        )

    assignments = _split_groups(df, seed, DATA.val_fraction, DATA.test_fraction)
    df["split"] = df["group_id"].map(assignments)
    df["include"] = True
    df["excluded_reason"] = ""

    if not excluded_rows.empty:
        excluded_rows["group_id"] = ""
        excluded_rows["split"] = "excluded"
        excluded_rows["include"] = False
        df = pd.concat([df, excluded_rows[df.columns]], ignore_index=True)

    outside_train_aug = df["is_augmented"] & (df["split"] != "train") & df["include"]
    df.loc[outside_train_aug, "include"] = False
    df.loc[outside_train_aug, "excluded_reason"] = "offline_augmentation_excluded_from_val_test"

    class_names = sorted(df["label"].unique())
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    df["label_idx"] = df["label"].map(class_to_idx).astype(int)
    df["sample_id"] = [
        f"{dataset_key}:{hashlib.sha1(rel.encode()).hexdigest()[:20]}" for rel in df["relative_path"]
    ]

    columns = [
        "sample_id", "dataset_key", "path", "relative_path", "label", "label_idx",
        "is_augmented", "original_id", "augmentation_link_method", "augmentation_detection",
        "group_id", "sha256", "dhash64", "width", "height", "split", "include", "excluded_reason",
    ]
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df[columns].sort_values(["split", "label", "relative_path"]).to_csv(output_csv, index=False)

    # Audit trail: every image the filename heuristic (not a declared subdir)
    # marked as augmented, so the researcher can review false positives.
    heuristic_flagged = df[df["augmentation_detection"] == "filename_heuristic"]
    heuristic_audit_path = None
    if not heuristic_flagged.empty:
        heuristic_audit_path = output_csv.with_suffix(".augmentation_heuristic_flags.csv")
        heuristic_flagged[["relative_path", "label", "split", "include", "original_id"]].to_csv(
            heuristic_audit_path, index=False
        )

    included = df[df["include"]]
    summary = {
        "dataset": spec.to_dict(),
        "root": str(root),
        "metadata_path": str(metadata_path) if metadata_path else None,
        "split_seed": seed,
        "near_duplicate_hamming": DATA.near_duplicate_hamming,
        "duplicate_links_csv": str(links_path) if links_path else None,
        "duplicate_links_sha256": sha256_file(links_path) if links_path and links_path.exists() else None,
        "n_duplicate_links": int(len(links)),
        "excluded_counts": Counter(excluded_rows["excluded_reason"]).most_common() if not excluded_rows.empty else [],
        "manifest_sha256": sha256_file(output_csv),
        "manifest_content_sha256": manifest_content_hash(df),
        "n_filename_heuristic_augmented": int(len(heuristic_flagged)),
        "augmentation_heuristic_audit": str(heuristic_audit_path) if heuristic_audit_path else None,
        "class_to_idx": class_to_idx,
        "n_discovered": int(len(df)),
        "n_included": int(len(included)),
        "n_invalid": len(invalid_images),
        "n_independent_groups": int(df[~df["is_augmented"]]["group_id"].nunique()),
        "split_counts": included.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(),
        "raw_split_counts": included[~included["is_augmented"]].groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(),
        "augmentation_counts": included[included["is_augmented"]].groupby(["split", "label"]).size().unstack(fill_value=0).to_dict(),
        "invalid_images": invalid_images,
        "duplicate_conflicts": duplicate_conflicts,
        "augmentation_link_methods": Counter(df["augmentation_link_method"]).most_common(),
    }
    summary_path = output_csv.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return output_csv, summary_path


def load_manifest(path: Path, verify_paths: bool = True) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path, keep_default_na=False)
    missing = REQUIRED_MANIFEST_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {path} is missing columns: {sorted(missing)}")
    df["include"] = df["include"].astype(str).str.lower().isin({"true", "1", "yes"})
    df["is_augmented"] = df["is_augmented"].astype(str).str.lower().isin({"true", "1", "yes"})
    if verify_paths:
        missing_paths = [p for p in df.loc[df["include"], "path"] if not Path(p).exists()]
        if missing_paths:
            raise FileNotFoundError(f"Manifest references {len(missing_paths)} missing images; first: {missing_paths[0]}")
    return df


def verify_split_integrity(df: pd.DataFrame) -> dict:
    included = df[df["include"]].copy()
    group_splits = included.groupby("group_id")["split"].nunique()
    leaking_groups = group_splits[group_splits > 1]
    hash_splits = included.groupby("sha256")["split"].nunique()
    leaking_hashes = hash_splits[hash_splits > 1]
    augmented_eval = included[included["is_augmented"] & included["split"].isin(["val", "test"])]
    sample_duplicates = included["sample_id"].duplicated().sum()
    result = {
        "n_included": int(len(included)),
        "leaking_groups": leaking_groups.index.tolist(),
        "leaking_exact_hashes": leaking_hashes.index.tolist(),
        "augmented_eval_rows": augmented_eval["sample_id"].tolist(),
        "duplicate_sample_ids": int(sample_duplicates),
        "valid": not (len(leaking_groups) or len(leaking_hashes) or len(augmented_eval) or sample_duplicates),
    }
    if not result["valid"]:
        raise ValueError(f"Manifest integrity failure: {json.dumps(result, indent=2)}")
    return result


def eval_geometry_transform(resolution: int, interpolation=transforms.InterpolationMode.BILINEAR):
    """The resize+crop geometry applied to eval/test images (no normalization).

    Anything compared pixel-for-pixel against a model's eval-time input or its
    Grad-CAM heatmap (e.g. a lesion mask) must go through this exact same
    geometry, or the two will disagree about which pixel is which.
    """
    return transforms.Compose([
        transforms.Resize(int(round(resolution * 1.14)), interpolation=interpolation),
        transforms.CenterCrop(resolution),
    ])


def build_transforms(resolution: int, train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(resolution, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(DATA.mean, DATA.std),
        ])
    return transforms.Compose([
        eval_geometry_transform(resolution),
        transforms.ToTensor(),
        transforms.Normalize(DATA.mean, DATA.std),
    ])


class ManifestImageDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, split: str, resolution: int, train_transform: bool):
        rows = manifest[(manifest["include"]) & (manifest["split"] == split)].copy()
        if rows.empty:
            raise ValueError(f"Manifest has no included rows for split={split!r}")
        self.rows = rows.sort_values("sample_id").reset_index(drop=True)
        self.transform = build_transforms(resolution, train=train_transform)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        with open_image(row["path"]) as image:
            image = image.convert("RGB")
        return self.transform(image), int(row["label_idx"]), str(row["sample_id"])


def _workspace_path(path: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else Path(__file__).resolve().parent / path


_CACHE_PATHS: Optional[Dict[str, str]] = None


def _path_key(path) -> str:
    import os
    return os.path.normcase(os.path.abspath(str(path)))


def open_image(path):
    """Open an image for a model input: the pre-resized cache copy when enabled.

    Training, evaluation and every analysis that feeds a model read images
    through this function, so all of them see the same pre-processing
    (tools/build_image_cache.py). An image missing from the cache is an error,
    not a silent fallback to the original file.
    """
    global _CACHE_PATHS
    if not DATA.use_image_cache:
        return Image.open(path)
    cache_dir = _workspace_path(DATA.image_cache_dir)
    if _CACHE_PATHS is None:
        table = pd.read_csv(cache_dir / "paths.csv", keep_default_na=False)
        _CACHE_PATHS = {_path_key(p): s for p, s in zip(table["path"], table["sha256"])}
    sha = _CACHE_PATHS.get(_path_key(path))
    if sha is None:
        raise FileNotFoundError(f"{path} is not in the image cache; run tools/build_image_cache.py")
    return Image.open(cache_dir / sha[:2] / f"{sha}.png")


def load_splits(manifest_path: Path, resolution: int):
    manifest = load_manifest(manifest_path)
    verify_split_integrity(manifest)
    class_table = manifest[["label", "label_idx"]].drop_duplicates().sort_values("label_idx")
    class_to_idx = dict(zip(class_table["label"], class_table["label_idx"].astype(int)))
    train_ds = ManifestImageDataset(manifest, "train", resolution, train_transform=True)
    val_ds = ManifestImageDataset(manifest, "val", resolution, train_transform=False)
    test_ds = ManifestImageDataset(manifest, "test", resolution, train_transform=False)
    return train_ds, val_ds, test_ds, class_to_idx



def load_train_val(manifest_path: Path, resolution: int, manifest: Optional[pd.DataFrame] = None):
    """Load only train and validation partitions; test rows are not instantiated.

    Pass an already-loaded-and-verified `manifest` (via `load_manifest` +
    `verify_split_integrity`) to avoid re-reading and re-verifying the CSV
    when the caller already has it in hand.
    """
    if manifest is None:
        manifest = load_manifest(manifest_path)
        verify_split_integrity(manifest)
    class_table = manifest[["label", "label_idx"]].drop_duplicates().sort_values("label_idx")
    class_to_idx = dict(zip(class_table["label"], class_table["label_idx"].astype(int)))
    return (
        ManifestImageDataset(manifest, "train", resolution, train_transform=True),
        ManifestImageDataset(manifest, "val", resolution, train_transform=False),
        class_to_idx,
    )


def load_test(manifest_path: Path, resolution: int):
    """Load only the locked test partition after the selection record exists."""
    manifest = load_manifest(manifest_path)
    verify_split_integrity(manifest)
    class_table = manifest[["label", "label_idx"]].drop_duplicates().sort_values("label_idx")
    class_to_idx = dict(zip(class_table["label"], class_table["label_idx"].astype(int)))
    return ManifestImageDataset(manifest, "test", resolution, train_transform=False), class_to_idx

def class_counts(
    manifest_path: Path,
    split: str = "train",
    num_classes: Optional[int] = None,
    manifest: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """Per-class row counts for `split`.

    `num_classes` should be the authoritative class count (e.g. from a
    caller's own `class_to_idx`) rather than left to be inferred from
    ``label_idx.max() + 1``, which silently disagrees with the caller's count
    whenever `label_idx` has a gap. When given, a mismatch raises instead of
    returning a wrongly-shaped array. Pass an already-loaded `manifest` to
    avoid re-reading the CSV.
    """
    if manifest is None:
        manifest = load_manifest(manifest_path)
    rows = manifest[(manifest["include"]) & (manifest["split"] == split)]
    inferred_n_classes = int(manifest["label_idx"].max()) + 1
    counts = np.bincount(rows["label_idx"].astype(int), minlength=num_classes or inferred_n_classes)
    if num_classes is not None and len(counts) != num_classes:
        raise ValueError(
            f"Manifest label_idx values are inconsistent with num_classes={num_classes}: "
            f"found a label_idx up to {len(counts) - 1}. label_idx must be contiguous "
            "0..num_classes-1 with no gaps."
        )
    return counts.astype(np.int64)


def get_calibration_images(manifest_path: Path, resolution: int, n_images: int, seed: int = 0):
    manifest = load_manifest(manifest_path)
    rows = manifest[(manifest["include"]) & (manifest["split"] == "val")].copy()
    if len(rows) > n_images:
        rows = rows.sample(n=n_images, random_state=seed)
    transform = build_transforms(resolution, train=False)
    for _, row in rows.sort_values("sample_id").iterrows():
        with open_image(row["path"]) as image:
            yield transform(image.convert("RGB")).unsqueeze(0).numpy().astype(np.float32)


def subset_by_fraction(dataset: ManifestImageDataset, fraction: float, seed: int) -> Dataset:
    """Class-stratified proxy subset preserving stable sample IDs."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1:
        return dataset
    rng = np.random.default_rng(seed)
    selected: List[int] = []
    for _, group in dataset.rows.groupby("label_idx"):
        n = max(1, int(round(len(group) * fraction)))
        selected.extend(rng.choice(group.index.to_numpy(), size=n, replace=False).tolist())
    # `dataset.rows` is always reset to a plain 0..len-1 RangeIndex in
    # ManifestImageDataset.__init__, so a selected row index is already its
    # position in `dataset.rows`.
    positions = sorted(set(selected))
    return torch.utils.data.Subset(dataset, positions)


def unpack_batch(batch):
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    return batch[0], batch[1], None


def _cli() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Build immutable leakage-controlled manifest")
    prep.add_argument("--dataset-key", required=True, choices=["tealeafbd", "tea_leaf_disease", "sri_lankan"])
    prep.add_argument("--root", required=True, type=Path)
    prep.add_argument("--output", required=True, type=Path)
    prep.add_argument("--metadata", type=Path, default=None)
    prep.add_argument("--allow-heuristic-augmentation-linking", action="store_true")
    prep.add_argument("--seed", type=int, default=DATA.split_seed)
    prep.add_argument("--duplicate-links", type=Path, default=DATA.duplicate_links_csv,
                      help="Verified duplicate link table (grouping rule iv).")
    prep.add_argument("--no-duplicate-links", action="store_true")

    verify = sub.add_parser("verify", help="Verify an existing manifest")
    verify.add_argument("--manifest", required=True, type=Path)

    args = parser.parse_args()
    if args.command == "prepare":
        manifest, summary = prepare_manifest(
            args.dataset_key, args.root, args.output, args.metadata,
            args.allow_heuristic_augmentation_linking, args.seed,
            None if args.no_duplicate_links else args.duplicate_links,
        )
        print(f"manifest: {manifest}\nsummary:  {summary}")
    else:
        result = verify_split_integrity(load_manifest(args.manifest))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _cli()
