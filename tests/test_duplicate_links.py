import pandas as pd
import pytest

from data import UnionFind
from duplicate_links import LINK_COLUMNS, apply_links, load_links, merge_links, save_links


def _link(a, b, la="x", lb="x", verdict="near-duplicate"):
    return {"dataset": "d", "a_relative_path": a, "b_relative_path": b, "a_label": la, "b_label": lb,
            "source": "test", "evidence": "", "verdict": verdict, "reviewer": "r", "review_date": "2026-09-29"}


def _manifest():
    return pd.DataFrame({"relative_path": ["p0", "p1", "p2", "p3"], "label": ["x", "x", "y", "x"]})


def test_apply_links_unions_same_label_pairs():
    union = UnionFind(4)
    conflicts = apply_links(_manifest(), pd.DataFrame([_link("p0", "p3")]), union)
    assert conflicts == []
    assert union.find(0) == union.find(3)
    assert union.find(1) != union.find(0)


def test_apply_links_reports_cross_label_without_merging():
    union = UnionFind(4)
    conflicts = apply_links(_manifest(), pd.DataFrame([_link("p1", "p2", "x", "y")]), union)
    assert len(conflicts) == 1 and conflicts[0]["type"] == "verified_cross_class"
    assert union.find(1) != union.find(2)


def test_apply_links_rejects_unknown_paths():
    with pytest.raises(KeyError):
        apply_links(_manifest(), pd.DataFrame([_link("p0", "missing")]), UnionFind(4))


def test_merge_links_treats_reversed_pairs_as_one_and_drops_self_links():
    links = merge_links(pd.DataFrame([_link("p0", "p3"), _link("p3", "p0"), _link("p1", "p1")]))
    assert len(links) == 1
    assert (links.loc[0, "a_relative_path"], links.loc[0, "b_relative_path"]) == ("p0", "p3")


def test_save_and_load_round_trip_and_reject_bad_verdicts(tmp_path):
    path = tmp_path / "links.csv"
    save_links(pd.DataFrame([_link("p0", "p3")]), path)
    loaded = load_links(path, dataset="d")
    assert list(loaded.columns) == LINK_COLUMNS and len(loaded) == 1
    pd.DataFrame([_link("p0", "p1", verdict="distinct")]).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_links(path)


def test_missing_link_file_means_no_links(tmp_path):
    assert load_links(tmp_path / "none.csv").empty
