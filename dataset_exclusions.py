"""Dataset-specific exclusion rules applied before duplicate grouping and splitting.

Tea_Leaf_Disease (Kaggle) mixes 1,730 camera photographs (named by capture time,
e.g. ``20211228_133013.jpg``) with 4,137 files named ``image_0_<n>.jpg``,
0 <= n < 10,000. That is the file naming of Keras ``ImageDataGenerator``
(``save_to_dir``: prefix, batch index, ``np.random.randint(1e4)``), and the
images are zoomed, rotated, mirrored or brightness-shifted copies. Their parent
photographs are mostly not in the release (only 18% match a photograph at SSCD
cosine >= 0.85), so they cannot be linked to a parent and are excluded, following
the rule that augmented images without a parent link are not used.
"""
from __future__ import annotations

import re

KERAS_AUGMENTATION = re.compile(r"(^|/)image_0_\d{1,4}\.(jpe?g|png)$", re.IGNORECASE)

RULES = {
    "tea_leaf_disease": [(KERAS_AUGMENTATION, "keras_augmentation_without_parent")],
}


def exclusion_reason(dataset: str, relative_path: str) -> str:
    """Return the exclusion reason for an image, or '' if it is kept."""
    for pattern, reason in RULES.get(dataset, []):
        if pattern.search(relative_path.replace("\\", "/")):
            return reason
    return ""
