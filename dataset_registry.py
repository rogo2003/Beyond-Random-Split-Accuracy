"""Dataset registry and metadata contracts for the three intended datasets.

Folder layouts may differ after download/extraction. The registry therefore
stores provenance and default subdirectory hints, while manifest preparation
accepts explicit command-line overrides.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    display_name: str
    source_url: str
    license: str
    expected_classes: Optional[int]
    root: Path
    doi: Optional[str] = None
    repository_version: Optional[str] = None
    reported_counts: Dict[str, int] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()
    raw_subdir: Optional[str] = None
    augmented_subdir: Optional[str] = None
    metadata_file: Optional[str] = None
    # Whether this dataset ships offline (pre-computed) augmented images that
    # must be leakage-controlled. Only when this is True does manifest
    # preparation apply the filename-based augmentation heuristic; on plain
    # ImageFolder datasets with no offline augmentation it stays False so that
    # a legitimate raw photo named e.g. "..._rotated.jpg" is never misflagged.
    has_offline_augmentation: bool = False
    generic_folders: Tuple[str, ...] = (
        "data", "dataset", "images", "image", "train", "training", "test",
        "validation", "valid", "val", "original", "raw", "augmented",
    )
    class_aliases: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["root"] = str(self.root)
        return d


REGISTRY: Dict[str, DatasetSpec] = {
    "tealeafbd": DatasetSpec(
        key="tealeafbd",
        display_name="teaLeafBD: Tea Leaf Disease Detection",
        source_url="https://www.kaggle.com/datasets/bmshahriaalam/tealeafbd-tea-leaf-disease-detection",
        license="CC BY 4.0",
        expected_classes=7,
        root=Path("data/tealeafbd"),
        doi="10.17632/744vznw5k2.3",
        repository_version="3",
        reported_counts={"repository_images": 5276},
        notes=(
            "Repository version 3 reports 5,276 images; some associated publications report 5,278. "
            "Use the immutable manifest count and explain any discrepancy.",
        ),
        class_aliases={
            "healthy leaf": "healthy",
            "tea algal leaf spot": "algal leaf spot",
            "red spider": "red spider",
        },
    ),
    "tea_leaf_disease": DatasetSpec(
        key="tea_leaf_disease",
        display_name="Tea_Leaf_Disease",
        source_url="https://www.kaggle.com/datasets/saikatdatta1994/tea-leaf-disease",
        license="Unknown; verify and document permission before publication",
        expected_classes=6,
        root=Path("data/tea-leaf-disease"),
        reported_counts={"reported_images": 5867},
        notes=(
            "The Kaggle page must be checked at download time for the exact license/permission terms.",
        ),
    ),
    "sri_lankan": DatasetSpec(
        key="sri_lankan",
        display_name="Sri Lankan Tea Leaf Dataset",
        source_url="https://data.mendeley.com/datasets/sjmy6k24d6",
        license="CC BY 4.0",
        expected_classes=6,
        root=Path("data/sri_lankan_tea_leaf"),
        doi="10.17632/sjmy6k24d6.4",
        repository_version="4",
        reported_counts={"raw_images": 1791, "offline_augmented_version_images": 5968},
        notes=(
            "Treat raw and offline-augmented collections as linked versions, not independent images.",
        ),
        raw_subdir="original",
        augmented_subdir="augmented",
        has_offline_augmentation=True,
        class_aliases={
            "algal_leaf_spot": "algal leaf spot",
            "black_blight": "black blight",
            "blister_blight": "blister blight",
            "gray_blight": "gray blight",
            "spider_mites": "spider mites",
        },
    ),
}


def get_spec(key: str, root: Optional[Path] = None) -> DatasetSpec:
    if key not in REGISTRY:
        raise KeyError(f"Unknown dataset key {key!r}. Available: {sorted(REGISTRY)}")
    spec = REGISTRY[key]
    if root is None:
        return spec
    data = spec.to_dict()
    data["root"] = Path(root)
    return DatasetSpec(**data)
