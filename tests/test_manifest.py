from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data import load_manifest, prepare_manifest, verify_split_integrity


def _image(path: Path, seed: int):
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)).save(path)


def test_sri_lankan_augmentations_are_training_only(tmp_path):
    classes = ["algal_leaf_spot", "black_blight", "blister_blight", "gray_blight", "spider_mites", "healthy"]
    metadata = []
    seed = 0
    for label in classes:
        for index in range(5):
            raw = tmp_path / "original" / label / f"{label}_{index}.jpg"
            aug = tmp_path / "augmented" / label / f"{label}_{index}_aug_1.jpg"
            _image(raw, seed); seed += 1
            _image(aug, seed); seed += 1
            metadata.append({"filename": aug.name, "original_image_id": raw.stem})
    metadata_path = tmp_path / "metadata.csv"
    pd.DataFrame(metadata).to_csv(metadata_path, index=False)
    manifest_path = tmp_path / "manifest.csv"
    prepare_manifest("sri_lankan", tmp_path, manifest_path, metadata_path=metadata_path)
    manifest = load_manifest(manifest_path)
    verify_split_integrity(manifest)
    included_aug = manifest[manifest.include & manifest.is_augmented]
    assert set(included_aug.split) <= {"train"}
    assert not manifest[manifest.include & manifest.is_augmented & manifest.split.isin(["val", "test"])].any().any()
