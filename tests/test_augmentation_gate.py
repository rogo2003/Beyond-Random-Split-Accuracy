import numpy as np
from PIL import Image

from data import load_manifest, prepare_manifest


def _img(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(path)


def test_raw_photo_with_aug_like_name_not_flagged_on_plain_dataset(tmp_path):
    # tea_leaf_disease has no offline augmentation; a legitimate raw photo whose
    # filename contains "rotated" must NOT be misclassified as an augmentation
    # (which previously aborted the whole manifest under strict linking).
    classes = ["red_leaf_spot", "algal_leaf_spot", "brown_blight", "gray_blight", "helopeltis", "healthy"]
    seed = 0
    for label in classes:
        for index in range(4):
            name = "field_rotated_view.jpg" if (label == "healthy" and index == 0) else f"{label}_{index}.jpg"
            _img(tmp_path / label / name, seed)
            seed += 1

    manifest_path = tmp_path / "manifest.csv"
    prepare_manifest("tea_leaf_disease", tmp_path, manifest_path)  # must not raise
    manifest = load_manifest(manifest_path)
    assert int(manifest["is_augmented"].sum()) == 0
    flagged = manifest[manifest["relative_path"].str.contains("field_rotated_view")]
    assert not bool(flagged.iloc[0]["is_augmented"])
    assert (manifest["augmentation_detection"] == "none").all()
