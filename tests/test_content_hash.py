import shutil

import numpy as np
from PIL import Image

from data import manifest_content_hash_from_path, prepare_manifest, sha256_file


def _img(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(path)


def _populate(root):
    classes = ["red_leaf_spot", "algal_leaf_spot", "brown_blight", "gray_blight", "helopeltis", "healthy"]
    seed = 0
    for label in classes:
        for index in range(4):
            _img(root / label / f"{label}_{index}.jpg", seed)
            seed += 1


def test_content_hash_is_path_independent(tmp_path):
    loc_a = tmp_path / "loc_a"
    loc_b = tmp_path / "loc_b"
    _populate(loc_a)
    shutil.copytree(loc_a, loc_b)  # identical bytes, different absolute location

    manifest_a = tmp_path / "a.csv"
    manifest_b = tmp_path / "b.csv"
    prepare_manifest("tea_leaf_disease", loc_a, manifest_a)
    prepare_manifest("tea_leaf_disease", loc_b, manifest_b)

    # The whole-file hash differs (absolute paths differ) ...
    assert sha256_file(manifest_a) != sha256_file(manifest_b)
    # ... but the split-relevant content hash is identical, so a checkpoint
    # trained against one location can be test-evaluated against the other.
    assert manifest_content_hash_from_path(manifest_a) == manifest_content_hash_from_path(manifest_b)
