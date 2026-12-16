import hashlib
import json
from pathlib import Path

import pandas as pd

from cross_dataset import build_cross_domain_manifest


COLUMNS = [
    "sample_id", "dataset_key", "path", "relative_path", "label", "label_idx",
    "is_augmented", "original_id", "group_id", "sha256", "dhash64", "split",
    "include", "excluded_reason",
]


def _row(root: Path, dataset: str, name: str, label: str, label_idx: int, split: str,
         content: bytes, dhash: int):
    path = root / f"{dataset}_{name}.jpg"
    path.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    return {
        "sample_id": f"{dataset}:{name}", "dataset_key": dataset,
        "path": str(path), "relative_path": path.name, "label": label,
        "label_idx": label_idx, "is_augmented": False, "original_id": name,
        "group_id": f"{dataset}:g:{name}", "sha256": digest, "dhash64": str(dhash),
        "split": split, "include": True, "excluded_reason": "",
    }


def test_cross_domain_manifest_removes_source_target_duplicate(tmp_path):
    source_rows = [
        _row(tmp_path, "source", "a_train", "algal", 0, "train", b"a", 1),
        _row(tmp_path, "source", "b_train", "healthy", 1, "train", b"b", 2),
        _row(tmp_path, "source", "a_val", "algal", 0, "val", b"c", 3),
        _row(tmp_path, "source", "b_val", "healthy", 1, "val", b"d", 4),
    ]
    target_rows = [
        _row(tmp_path, "target", "a_test", "algal spot", 0, "test", b"e", 10),
        _row(tmp_path, "target", "b_test", "healthy leaf", 1, "test", b"f", 11),
        # Exact duplicate of source/a_train and therefore excluded.
        _row(tmp_path, "target", "duplicate", "algal spot", 0, "test", b"a", 20),
    ]
    source_path = tmp_path / "source.csv"
    target_path = tmp_path / "target.csv"
    pd.DataFrame(source_rows)[COLUMNS].to_csv(source_path, index=False)
    pd.DataFrame(target_rows)[COLUMNS].to_csv(target_path, index=False)
    taxonomy = tmp_path / "taxonomy.json"
    taxonomy.write_text(json.dumps({
        "source": {"algal": "algal leaf spot", "healthy": "healthy"},
        "target": {"algal spot": "algal leaf spot", "healthy leaf": "healthy"},
    }))
    output = tmp_path / "cross.csv"
    _, summary_path = build_cross_domain_manifest(
        source_path, target_path, taxonomy, output, hamming_threshold=0
    )
    result = pd.read_csv(output)
    summary = json.loads(summary_path.read_text())
    assert set(result["label"]) == {"algal leaf spot", "healthy"}
    assert summary["target_test_n"] == 2
    assert len(summary["target_duplicate_exclusions"]) == 1
    assert summary["target_duplicate_exclusions"][0]["sample_id"] == "target:duplicate"
