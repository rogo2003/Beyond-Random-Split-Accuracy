"""Grouping and exclusion rules added for the final manifests (sec:dedup rules iv, exclusions)."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import data
from data import load_manifest, prepare_manifest, verify_split_integrity
from duplicate_links import LINK_COLUMNS

CLASSES = ["algal_spot", "brown_blight", "gray_blight", "healthy", "helopeltis", "red_spot"]


def _image(path: Path, seed: int):
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)).save(path)


def _tea_leaf_disease(root: Path, per_class: int = 8) -> None:
    seed = 0
    for label in CLASSES:
        for i in range(per_class):
            _image(root / label / f"2021122{i}_1000{i:02d}.jpg", seed); seed += 1
        _image(root / label / f"image_0_{seed}.jpg", seed); seed += 1  # Keras-style copy


def _link(a: str, b: str, la: str, lb: str) -> dict:
    return {"dataset": "tea_leaf_disease", "a_relative_path": a, "b_relative_path": b, "a_label": la,
            "b_label": lb, "source": "test", "evidence": "", "verdict": "near-duplicate",
            "reviewer": "test", "review_date": "2026-09-29"}


def test_keras_copies_are_excluded_and_never_split(tmp_path):
    _tea_leaf_disease(tmp_path)
    out = tmp_path / "m.csv"
    prepare_manifest("tea_leaf_disease", tmp_path, out)
    manifest = load_manifest(out)
    copies = manifest[manifest.relative_path.str.contains("image_0_")]
    assert len(copies) == len(CLASSES)
    assert not copies.include.any()
    assert set(copies.split) == {"excluded"}
    assert set(copies.excluded_reason) == {"keras_augmentation_without_parent"}
    verify_split_integrity(manifest)


def test_links_force_one_group_and_cross_label_links_exclude_both(tmp_path):
    root = tmp_path / "ds"
    _tea_leaf_disease(root)
    a, b = "gray_blight/20211220_100000.jpg", "gray_blight/20211227_100007.jpg"
    c, d = "healthy/20211221_100001.jpg", "helopeltis/20211221_100001.jpg"
    links = tmp_path / "links.csv"
    pd.DataFrame([_link(a, b, "gray blight", "gray blight"), _link(c, d, "healthy", "helopeltis")],
                 columns=LINK_COLUMNS).to_csv(links, index=False)
    out = tmp_path / "m.csv"
    prepare_manifest("tea_leaf_disease", root, out, duplicate_links_csv=links)
    manifest = load_manifest(out).set_index("relative_path")
    assert manifest.at[a, "group_id"] == manifest.at[b, "group_id"]
    assert manifest.at[a, "split"] == manifest.at[b, "split"]
    for path in (c, d):
        assert not manifest.at[path, "include"]
        assert manifest.at[path, "excluded_reason"] == "verified_cross_class_duplicate"
    verify_split_integrity(manifest.reset_index())


def test_open_image_reads_the_cache_and_refuses_unknown_paths(tmp_path, monkeypatch):
    original = tmp_path / "orig.jpg"
    _image(original, 1)
    cache = tmp_path / "cache"
    (cache / "ab").mkdir(parents=True)
    Image.new("RGB", (7, 5), "red").save(cache / "ab" / "abc.png")
    pd.DataFrame({"path": [str(original)], "sha256": ["abc"]}).to_csv(cache / "paths.csv", index=False)
    monkeypatch.setattr(data, "DATA", data.DATA.__class__(image_cache_dir=cache, use_image_cache=True))
    monkeypatch.setattr(data, "_CACHE_PATHS", None)
    with data.open_image(original) as image:
        assert image.size == (7, 5)
    try:
        data.open_image(tmp_path / "other.jpg")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("an image missing from the cache must raise")
