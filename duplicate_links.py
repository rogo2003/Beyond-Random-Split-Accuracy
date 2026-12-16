"""Verified duplicate links: grouping rule (iv) of the manuscript (sec:dedup).

A link says that two raw images of one dataset show the same capture or the
same leaf and scene, as judged visually. Links come from two reviews:

* ``hash_band_review``   the per-band visual review of difference-hash pairs
                         (audits/tau_sensitivity/band_review_verdicts.csv);
* ``sscd_bin_rule``      SSCD pairs at or above the per-dataset similarity s*
                         (accepted without individual review, by the precision
                         rule of tools/embedding_pairs_audit.py);
* ``sscd_individual``    SSCD pairs in [0.75, s*) verified one by one;
* ``human_second_review`` pairs the first review rejected but the blind human
                         second review (consensus, or third-reviewer
                         adjudication) accepted. Pairs it rejected are removed
                         from the other sources (tools/embedding_pairs_audit.py
                         links --human-review).

Links are keyed by ``relative_path`` (stable across manifest rebuilds; the
``sample_id`` is derived from it) and stored in configs/duplicate_links.csv.

``apply_links`` is the only function data.py needs: it unions the linked rows
and returns cross-label links as conflicts, which the caller must exclude
(the manuscript treats them as labelling conflicts). Unknown paths raise, so a
stale link table cannot be silently ignored.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pandas as pd

LINK_COLUMNS = [
    "dataset", "a_relative_path", "b_relative_path", "a_label", "b_label",
    "source", "evidence", "verdict", "reviewer", "review_date",
]
ACCEPTED_VERDICTS = {"duplicate", "near-duplicate"}
DEFAULT_LINKS = Path(__file__).resolve().parent / "configs" / "duplicate_links.csv"


def empty_links() -> pd.DataFrame:
    return pd.DataFrame(columns=LINK_COLUMNS)


def load_links(path: Path = DEFAULT_LINKS, dataset: str | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return empty_links()
    links = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(LINK_COLUMNS) - set(links.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    bad = links[~links["verdict"].isin(ACCEPTED_VERDICTS)]
    if len(bad):
        raise ValueError(f"{path}: {len(bad)} link(s) with a verdict other than {sorted(ACCEPTED_VERDICTS)}")
    if dataset is not None:
        links = links[links["dataset"] == dataset]
    return links.reset_index(drop=True)


def _canonical(links: pd.DataFrame) -> pd.DataFrame:
    """Order each pair so (a, b) and (b, a) are the same link."""
    links = links.copy()
    swap = links["a_relative_path"] > links["b_relative_path"]
    for a, b in (("a_relative_path", "b_relative_path"), ("a_label", "b_label")):
        links.loc[swap, [a, b]] = links.loc[swap, [b, a]].to_numpy()
    return links


def merge_links(*frames: pd.DataFrame) -> pd.DataFrame:
    """Concatenate link tables; the first occurrence of a pair wins."""
    frames = [f for f in frames if len(f)]
    if not frames:
        return empty_links()
    links = _canonical(pd.concat(frames, ignore_index=True)[LINK_COLUMNS])
    links = links[links["a_relative_path"] != links["b_relative_path"]]
    return links.drop_duplicates(["dataset", "a_relative_path", "b_relative_path"]).reset_index(drop=True)


def save_links(links: pd.DataFrame, path: Path = DEFAULT_LINKS) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    merge_links(links).sort_values(["dataset", "a_relative_path", "b_relative_path"]).to_csv(path, index=False)


def apply_links(df: pd.DataFrame, links: pd.DataFrame, union) -> List[dict]:
    """Union linked rows of ``df`` in ``union``; return cross-label links as conflicts.

    ``df`` must have a positional index 0..n-1 (as in data._cluster_duplicates)
    and the columns ``relative_path`` and ``label``.
    """
    if links.empty:
        return []
    position = {rel: i for i, rel in enumerate(df["relative_path"])}
    unknown = sorted((set(links["a_relative_path"]) | set(links["b_relative_path"])) - set(position))
    if unknown:
        raise KeyError(f"{len(unknown)} linked path(s) are not in the manifest, e.g. {unknown[:3]}")
    conflicts: List[dict] = []
    for row in links.itertuples(index=False):
        a, b = position[row.a_relative_path], position[row.b_relative_path]
        if df.at[a, "label"] != df.at[b, "label"]:
            conflicts.append({"type": "verified_cross_class", "labels": [df.at[a, "label"], df.at[b, "label"]],
                              "paths": [row.a_relative_path, row.b_relative_path], "source": row.source})
            continue
        union.union(a, b)
    return conflicts


def links_from_hash_review(verdicts_csv: Path, manifests: dict[str, pd.DataFrame],
                           reviewer: str, review_date: str) -> pd.DataFrame:
    """Accepted pairs of the difference-hash band review, keyed by relative path.

    Pairs with an image that is not in ``manifests`` (e.g. removed by a dataset
    exclusion rule) are skipped: the link is moot once either image is gone.
    """
    review = pd.read_csv(verdicts_csv, dtype=str, keep_default_na=False)
    review = review[review["verdict"].isin(ACCEPTED_VERDICTS)]
    rows = []
    for r in review.itertuples(index=False):
        manifest = manifests[r.dataset].set_index("sample_id")
        if r.a_sample_id not in manifest.index or r.b_sample_id not in manifest.index:
            continue
        rows.append({
            "dataset": r.dataset,
            "a_relative_path": manifest.at[r.a_sample_id, "relative_path"],
            "b_relative_path": manifest.at[r.b_sample_id, "relative_path"],
            "a_label": r.a_label, "b_label": r.b_label,
            "source": "hash_band_review", "evidence": f"hamming={r.hamming}",
            "verdict": r.verdict, "reviewer": reviewer, "review_date": review_date,
        })
    return merge_links(pd.DataFrame(rows, columns=LINK_COLUMNS))


def link_rows(dataset: str, pairs: Iterable[dict], source: str, reviewer: str, review_date: str) -> pd.DataFrame:
    """Build link rows from dicts with a/b relative paths, labels, evidence and verdict."""
    rows = [{"dataset": dataset, "source": source, "reviewer": reviewer, "review_date": review_date, **p}
            for p in pairs]
    return merge_links(pd.DataFrame(rows, columns=LINK_COLUMNS))
