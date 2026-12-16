from pathlib import Path

import pytest

from audit_datasets import audit


def test_audit_reports_missing_manifest_as_upstream_failure(tmp_path: Path):
    missing = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="Manifest preparation may have failed"):
        audit([missing], tmp_path / "report.json")
