"""SSCD embedding stage for duplicate grouping (manuscript sec:dup_audit, step 5).

Extends tools/embedding_duplicate_audit.py (test vs train/val only) to what
the amended protocol needs: every within-dataset pair, a per-dataset
similarity cut-off s* chosen by visual precision, and links for grouping.

Subcommands (run in order; each writes under audits/embedding_pairs/):

``embed``   Embed every raw image of the study datasets and the external
            datasets with SSCD (cached; shares the cache format of
            embedding_duplicate_audit.py).
``pairs``   For each study dataset, list all pairs with cosine >= 0.65 across
            classes and splits, and draw the review sample: up to 20 pairs per
            bin of width 0.05 from 0.75 upward, plus 10 calibration pairs in
            [0.65, 0.75). Writes review_pairs.csv and review_sheet.html.
``rule``    Read the verdicts, report precision per bin (Clopper-Pearson 95%),
            choose s* per dataset (lowest bin edge such that the pooled
            precision of all reviewed pairs at or above it is >= 0.95 and no
            pair at or above it has differing labels), and write the pairs in
            [0.75, s*) that need individual review: only bins whose sampled
            precision is >= 0.5; the other bins are not linked and their
            expected number of true duplicates is written to
            residual_unlinked.csv.
``links``   Write configs/duplicate_links.csv from the hash band review, the
            pairs >= s*, and the individually verified pairs.
``cross``   Source train+val vs target test for the six study pairs (aligned
            classes of configs/taxonomy_map.json) and vs every external image
            (configs/taxonomy_map_external.json); flags cosine >= 0.75 for review.

Uncertain verdicts count as not duplicate. Nothing here writes to runs/,
data/manifests/ or config.py.
"""
from __future__ import annotations

import argparse
import datetime
import html
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_manifest, normalize_name
from dataset_exclusions import exclusion_reason
from duplicate_links import ACCEPTED_VERDICTS, LINK_COLUMNS, link_rows, links_from_hash_review, merge_links, save_links
from embedding_duplicate_audit import _build_backend, _embed

ROOT = Path(__file__).resolve().parents[1]
STUDY = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
EXTERNAL = ["tea_sickness_kenya", "tealeafdiseasebd"]
OUT = ROOT / "audits" / "embedding_pairs"
CACHE = ROOT / "audits" / "embedding_duplicate_audit" / "sscd"
FLOOR, FLAG = 0.65, 0.75
BIN_EDGES = [0.75, 0.80, 0.85, 0.90, 0.95, 1.0001]
PER_BIN, CALIBRATION, MIN_PRECISION, SEED = 20, 10, 0.95, 2026
REVIEW_PRECISION = 0.5  # bins below s* reviewed pair by pair only if sampled precision >= this


def _manifest(dataset: str) -> pd.DataFrame:
    folder = "external_manifests" if dataset in EXTERNAL else "manifests"
    df = load_manifest(ROOT / "data" / folder / f"{dataset}.csv", verify_paths=False)
    return df[df["include"] & ~df["is_augmented"]].reset_index(drop=True)


def _embeddings(dataset: str, df: pd.DataFrame) -> np.ndarray:
    stored = np.load(CACHE / f"embeddings_{dataset}.npz", allow_pickle=False)
    index = {sid: i for i, sid in enumerate(stored["sample_id"].tolist())}
    missing = [sid for sid in df["sample_id"] if sid not in index]
    if missing:
        raise RuntimeError(f"{dataset}: {len(missing)} images have no cached embedding; rerun `embed`")
    return stored["embedding"][[index[sid] for sid in df["sample_id"]]]


def _kept(dataset: str) -> pd.DataFrame:
    """Raw images after the dataset exclusion rules (dataset_exclusions.py)."""
    df = _manifest(dataset)
    keep = df["relative_path"].map(lambda p: exclusion_reason(dataset, p) == "")
    return df[keep].reset_index(drop=True)


def _hamming(a, b) -> int:
    return (int(a) ^ int(b)).bit_count()


def _bin(cos: float) -> str:
    if cos < FLAG:
        return f"[{FLOOR:.2f},{FLAG:.2f})"
    for lo, hi in zip(BIN_EDGES, BIN_EDGES[1:]):
        if lo <= cos < hi:
            return f"[{lo:.2f},{min(hi, 1.0):.2f}{']' if hi > 1 else ')'}"
    raise ValueError(cos)


def _clopper_pearson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def _sheet(path: Path, rows: pd.DataFrame, title: str) -> None:
    def img(p: str) -> str:
        return f'<img src="{html.escape(Path(p).as_uri())}" loading="lazy">'
    body = "\n".join(
        f"<tr><td>{r.review_id}</td><td>{html.escape(r.dataset)}<br>{html.escape(r.bin)}<br>"
        f"cos={r.cosine:.3f}<br>hash={r.hash_bits}</td>"
        f"<td>{img(r.a_path)}<br>{html.escape(r.a_label)} / {r.a_split}</td>"
        f"<td>{img(r.b_path)}<br>{html.escape(r.b_label)} / {r.b_split}</td></tr>"
        for r in rows.itertuples(index=False))
    path.write_text(
        f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>"
        "<style>body{font-family:sans-serif}td{vertical-align:top;padding:6px;border-bottom:1px solid #ccc}"
        "img{width:260px;height:260px;object-fit:contain;background:#eee}</style>"
        f"<h2>{html.escape(title)}</h2><p>Record verdicts (duplicate / near-duplicate / distinct / uncertain) "
        "in the matching CSV by review_id.</p>"
        f"<table><tr><th>id</th><th>pair</th><th>image a</th><th>image b</th></tr>{body}</table>",
        encoding="utf-8")


def cmd_embed(args) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, transform = _build_backend("sscd", args.sscd_checkpoint, device)
    for dataset in STUDY + EXTERNAL:
        df = _manifest(dataset)
        cache = CACHE / f"embeddings_{dataset}.npz"
        if cache.exists() and np.load(cache)["sample_id"].tolist() == df["sample_id"].tolist():
            print(f"{dataset}: cached ({len(df)})")
            continue
        print(f"{dataset}: embedding {len(df)} images", flush=True)
        emb = _embed(df["path"].tolist(), model, transform, device, args.batch_size, args.num_workers)
        np.savez_compressed(cache, sample_id=np.array(df["sample_id"].tolist()), embedding=emb)


def _all_pairs(df: pd.DataFrame, emb: np.ndarray, block: int = 2048) -> pd.DataFrame:
    rows = []
    for start in range(0, len(df), block):
        sims = emb[start:start + block] @ emb.T
        for local, i in enumerate(range(start, min(start + block, len(df)))):
            js = np.flatnonzero(sims[local, i + 1:] >= FLOOR) + i + 1
            rows.extend((i, int(j), float(sims[local, j])) for j in js)
    pairs = pd.DataFrame(rows, columns=["i", "j", "cosine"])
    a, b = df.iloc[pairs["i"]].reset_index(drop=True), df.iloc[pairs["j"]].reset_index(drop=True)
    return pd.DataFrame({
        "cosine": pairs["cosine"].round(4),
        "hash_bits": [_hamming(x, y) for x, y in zip(a["dhash64"], b["dhash64"])],
        "a_sample_id": a["sample_id"], "a_relative_path": a["relative_path"], "a_label": a["label"],
        "a_split": a["split"], "a_path": a["path"],
        "b_sample_id": b["sample_id"], "b_relative_path": b["relative_path"], "b_label": b["label"],
        "b_split": b["split"], "b_path": b["path"],
    })


def cmd_pairs(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    samples, summary = [], []
    for dataset in STUDY:
        df = _kept(dataset)
        pairs = _all_pairs(df, _embeddings(dataset, df))
        pairs.insert(0, "dataset", dataset)
        pairs["bin"] = pairs["cosine"].map(_bin)
        pairs["same_label"] = pairs["a_label"] == pairs["b_label"]
        pairs["cross_split"] = pairs["a_split"] != pairs["b_split"]
        pairs.to_csv(OUT / f"pairs_{dataset}.csv", index=False)
        for name, group in pairs.groupby("bin"):
            size = CALIBRATION if name.startswith(f"[{FLOOR:.2f}") else PER_BIN
            take = group.iloc[rng.choice(len(group), size=min(size, len(group)), replace=False)]
            samples.append(take)
            summary.append({"dataset": dataset, "bin": name, "n_pairs": len(group), "n_sampled": len(take),
                            "n_cross_label": int((~group["same_label"]).sum()),
                            "n_cross_split": int(group["cross_split"].sum())})
        print(f"{dataset}: {len(pairs)} pairs >= {FLOOR}; >= {FLAG}: {(pairs['cosine'] >= FLAG).sum()}")
    review = pd.concat(samples, ignore_index=True).sort_values(["dataset", "cosine"], ascending=[True, False])
    review.insert(0, "review_id", range(1, len(review) + 1))
    review["verdict"] = ""
    review.to_csv(OUT / "review_pairs.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "pairs_summary.csv", index=False)
    _sheet(OUT / "review_sheet.html", review, "SSCD within-dataset pairs: per-bin sample")
    print(pd.DataFrame(summary).to_string(index=False))


def cmd_rule(args) -> None:
    review = pd.read_csv(OUT / "review_pairs.csv", keep_default_na=False)
    if (review["verdict"] == "").any():
        raise ValueError(f"{(review['verdict'] == '').sum()} review pairs have no verdict yet")
    review["accepted"] = review["verdict"].isin(ACCEPTED_VERDICTS)
    precision_rows, rule_rows, individual, residual_rows = [], [], [], []
    for dataset in STUDY:
        pairs = pd.read_csv(OUT / f"pairs_{dataset}.csv", keep_default_na=False)
        r = review[review["dataset"] == dataset]
        for name, g in r.groupby("bin"):
            k, n = int(g["accepted"].sum()), len(g)
            lo, hi = _clopper_pearson(k, n)
            precision_rows.append({"dataset": dataset, "bin": name, "n_reviewed": n, "n_accepted": k,
                                   "n_uncertain": int((g["verdict"] == "uncertain").sum()),
                                   "precision": round(k / n, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
        s_star = None
        for edge in reversed(BIN_EDGES[:-1]):
            if not (pairs["cosine"] >= edge).any():
                continue  # empty top bins do not stop the descent
            above = r[r["cosine"] >= edge]
            if len(above) and above["accepted"].mean() >= MIN_PRECISION and \
                    pairs.loc[pairs["cosine"] >= edge, "same_label"].astype(str).eq("True").all():
                s_star = edge
            else:
                break
        rule_rows.append({"dataset": dataset, "s_star": s_star,
                          "n_pairs_ge_s_star": int((pairs["cosine"] >= (s_star or 2)).sum())})
        precision = {row["bin"]: row["precision"] for row in precision_rows if row["dataset"] == dataset}
        low = pairs[(pairs["cosine"] >= FLAG) & (pairs["cosine"] < (s_star or 2))]
        reviewed_bins = [b for b in low["bin"].unique() if precision.get(b, 0) >= REVIEW_PRECISION]
        individual.append(low[low["bin"].isin(reviewed_bins)])
        for b in sorted(set(low["bin"]) - set(reviewed_bins)):
            n = int((low["bin"] == b).sum())
            g = r[r["bin"] == b]
            k, m = int(g["accepted"].sum()), len(g)
            lo, hi = _clopper_pearson(k, m)
            residual_rows.append({"dataset": dataset, "bin": b, "n_pairs": n, "sampled_precision": round(k / m, 3),
                                  "expected_duplicates": round(n * k / m, 1),
                                  "expected_ci_low": round(n * lo, 1), "expected_ci_high": round(n * hi, 1)})
    pd.DataFrame(precision_rows).to_csv(OUT / "precision_by_bin.csv", index=False)
    pd.DataFrame(rule_rows).to_csv(OUT / "s_star.csv", index=False)
    pd.DataFrame(residual_rows).to_csv(OUT / "residual_unlinked.csv", index=False)
    individual = pd.concat(individual, ignore_index=True).sort_values(["dataset", "cosine"], ascending=[True, False])
    individual.insert(0, "review_id", range(1, len(individual) + 1))
    individual["verdict"] = ""
    individual.to_csv(OUT / "individual_review.csv", index=False)
    _sheet(OUT / "individual_review.html", individual, "SSCD pairs in [0.75, s*): individual review")
    print(pd.DataFrame(precision_rows).to_string(index=False))
    print(pd.DataFrame(rule_rows).to_string(index=False))
    print(pd.DataFrame(residual_rows).to_string(index=False))
    print(f"{len(individual)} pairs need individual review")


def _human_review_overrides(final_csv: Path, manifests: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Final blind human verdicts (consensus or third reviewer) keyed by relative path.

    Returns dataset, a/b relative paths and labels, and final_accepted for every
    pair of the second-review sample (tools/make_blind_review.py resolve).
    """
    final = pd.read_csv(final_csv, keep_default_na=False)
    lookup = []
    band = pd.read_csv(ROOT / "audits" / "tau_sensitivity" / "band_review_pairs.csv", keep_default_na=False)
    for p in band.itertuples(index=False):
        m = manifests[p.dataset].set_index("sample_id")
        if p.a_sample_id in m.index and p.b_sample_id in m.index:
            lookup.append({"source": "hash_band_review", "review_id": p.review_id,
                           "a_relative_path": m.at[p.a_sample_id, "relative_path"],
                           "b_relative_path": m.at[p.b_sample_id, "relative_path"],
                           "a_label": p.a_label, "b_label": p.b_label, "evidence": f"hamming={p.hamming}"})
    for name, source in (("review_pairs.csv", "sscd_sample"), ("individual_review.csv", "sscd_individual")):
        for p in pd.read_csv(OUT / name, keep_default_na=False).itertuples(index=False):
            lookup.append({"source": source, "review_id": p.review_id, "a_relative_path": p.a_relative_path,
                           "b_relative_path": p.b_relative_path, "a_label": p.a_label, "b_label": p.b_label,
                           "evidence": f"cos={p.cosine:.3f}"})
    out = final.merge(pd.DataFrame(lookup), on=["source", "review_id"], how="left")
    if out["a_relative_path"].isna().any():
        raise ValueError(f"{final_csv}: some reviewed pairs could not be matched to a review file")
    out["final_accepted"] = out["final_accepted"].astype(str).eq("True")
    return out


def cmd_links(args) -> None:
    today = args.review_date or datetime.date.today().isoformat()
    manifests = {d: _kept(d) for d in STUDY}
    frames = [links_from_hash_review(ROOT / "audits" / "tau_sensitivity" / "band_review_verdicts.csv",
                                     manifests, args.reviewer, args.hash_review_date)]
    s_star = pd.read_csv(OUT / "s_star.csv").set_index("dataset")["s_star"]
    for dataset in STUDY:
        if pd.isna(s_star[dataset]):
            continue
        pairs = pd.read_csv(OUT / f"pairs_{dataset}.csv", keep_default_na=False)
        auto = pairs[pairs["cosine"] >= s_star[dataset]]
        frames.append(link_rows(dataset, [
            {"a_relative_path": p.a_relative_path, "b_relative_path": p.b_relative_path, "a_label": p.a_label,
             "b_label": p.b_label, "evidence": f"cos={p.cosine:.3f}; s*={s_star[dataset]:.2f}",
             "verdict": "near-duplicate"} for p in auto.itertuples(index=False)],
            "sscd_bin_rule", args.reviewer, today))
    # Every sampled pair judged a duplicate is linked, whatever its bin.
    sampled = pd.read_csv(OUT / "review_pairs.csv", keep_default_na=False)
    for dataset, g in sampled[sampled["verdict"].isin(ACCEPTED_VERDICTS)].groupby("dataset"):
        frames.append(link_rows(dataset, [
            {"a_relative_path": p.a_relative_path, "b_relative_path": p.b_relative_path, "a_label": p.a_label,
             "b_label": p.b_label, "evidence": f"cos={p.cosine:.3f}; sampled", "verdict": p.verdict}
            for p in g.itertuples(index=False)], "sscd_sample_review", args.reviewer, today))
    individual = pd.read_csv(OUT / "individual_review.csv", keep_default_na=False)
    if (individual["verdict"] == "").any():
        raise ValueError("individual_review.csv has pairs without a verdict")
    for dataset, g in individual[individual["verdict"].isin(ACCEPTED_VERDICTS)].groupby("dataset"):
        frames.append(link_rows(dataset, [
            {"a_relative_path": p.a_relative_path, "b_relative_path": p.b_relative_path, "a_label": p.a_label,
             "b_label": p.b_label, "evidence": f"cos={p.cosine:.3f}", "verdict": p.verdict}
            for p in g.itertuples(index=False)], "sscd_individual", args.reviewer, today))
    links = merge_links(*frames)
    # The blind human second review (with third-reviewer adjudication) overrides the first review
    # on the pairs it covers: accepted pairs are linked, rejected pairs are unlinked.
    if args.human_review is not None:
        human = _human_review_overrides(args.human_review, manifests)
        decision = {(h.dataset, *sorted([h.a_relative_path, h.b_relative_path])): h for h in human.itertuples(index=False)}
        key = list(zip(links["dataset"], links["a_relative_path"], links["b_relative_path"]))
        removed = [k for k in key if k in decision and not decision[k].final_accepted]
        links = links[[k not in set(removed) for k in key]]
        missing = [h for k, h in decision.items() if h.final_accepted and k not in set(key)]
        added = pd.concat([link_rows(h.dataset, [
            {"a_relative_path": h.a_relative_path, "b_relative_path": h.b_relative_path, "a_label": h.a_label,
             "b_label": h.b_label, "evidence": f"{h.evidence}; blind {h.final_basis}", "verdict": "near-duplicate"}],
            "human_second_review", args.human_reviewer, args.human_review_date) for h in missing]) if missing else None
        links = merge_links(links, added) if added is not None else links
        pd.DataFrame([{"dataset": k[0], "a_relative_path": k[1], "b_relative_path": k[2], "change": "removed"}
                      for k in removed]
                     + [{"dataset": h.dataset, "a_relative_path": h.a_relative_path,
                         "b_relative_path": h.b_relative_path, "change": "added"} for h in missing]).to_csv(
            args.output.with_name(args.output.stem + "_human_overrides.csv"), index=False)
        print(f"human second review: {len(decision)} pairs, {len(removed)} link(s) removed, {len(missing)} added")
    save_links(links, args.output)
    print(links.groupby(["dataset", "source"]).size().to_string())
    print(f"wrote {len(links)} links to {args.output}")


def cmd_cross(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    def load(name):
        raw = json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))
        return {k: {normalize_name(label): canon for label, canon in m.items()}
                for k, m in raw.items() if not k.startswith("_")}
    study_map, ext_map = load("taxonomy_map.json"), load("taxonomy_map_external.json")
    frames = {d: _kept(d) for d in STUDY + EXTERNAL}
    embs = {d: _embeddings(d, frames[d]) for d in frames}
    flagged, summary = [], []
    jobs = [(s, t, study_map) for s, t in permutations(STUDY, 2)] + [(s, t, ext_map) for s in STUDY for t in EXTERNAL]
    for source, target, mapping in jobs:
        common = {v for v in mapping[source].values() if v} & {v for v in mapping[target].values() if v}
        src_mask = (frames[source]["split"].isin({"train", "val"})
                    & frames[source]["label"].map(normalize_name).map(mapping[source]).isin(common)).to_numpy()
        tgt_mask = ((frames[target]["split"] == "test")
                    & frames[target]["label"].map(normalize_name).map(mapping[target]).isin(common)).to_numpy()
        src, tgt = frames[source][src_mask].reset_index(drop=True), frames[target][tgt_mask].reset_index(drop=True)
        sims = embs[target][tgt_mask] @ embs[source][src_mask].T
        nn = sims.argmax(axis=1)
        best = sims[np.arange(len(tgt)), nn]
        summary.append({"source": source, "target": target, "n_target": len(tgt), "max_cosine": round(float(best.max()), 4),
                        "n_ge_0.65": int((best >= FLOOR).sum()), "n_ge_0.75": int((best >= FLAG).sum())})
        for i in np.flatnonzero(best >= FLAG):
            s = src.iloc[nn[i]]
            flagged.append({"dataset": f"{source}->{target}", "bin": _bin(float(best[i])), "cosine": round(float(best[i]), 4),
                            "hash_bits": _hamming(tgt.at[i, "dhash64"], s["dhash64"]),
                            "a_sample_id": tgt.at[i, "sample_id"], "a_label": tgt.at[i, "label"], "a_split": "test",
                            "a_path": tgt.at[i, "path"], "b_sample_id": s["sample_id"], "b_label": s["label"],
                            "b_split": s["split"], "b_path": s["path"]})
    pd.DataFrame(summary).to_csv(OUT / "cross_summary.csv", index=False)
    review = pd.DataFrame(flagged)
    if len(review):
        review.insert(0, "review_id", range(1, len(review) + 1))
        review["verdict"] = ""
        _sheet(OUT / "cross_review.html", review, "SSCD cross-dataset matches (target test vs source train+val)")
    review.to_csv(OUT / "cross_review.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    embed = sub.add_parser("embed")
    embed.add_argument("--sscd-checkpoint", type=Path, default=ROOT / "checkpoints" / "sscd_disc_mixup.torchscript.pt")
    embed.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    embed.add_argument("--batch-size", type=int, default=32)
    embed.add_argument("--num-workers", type=int, default=2)
    sub.add_parser("pairs")
    sub.add_parser("rule")
    links = sub.add_parser("links")
    links.add_argument("--reviewer", required=True)
    links.add_argument("--hash-review-date", default="2026-09-29")
    links.add_argument("--review-date", default="2026-09-29", help="date of the SSCD reviews (not of the rebuild)")
    links.add_argument("--human-review", type=Path, default=None,
                       help="final_verdicts.csv from make_blind_review.py resolve; overrides the first review")
    links.add_argument("--human-reviewer", default="", help="reviewer field for links added by the human review")
    links.add_argument("--human-review-date", default="")
    links.add_argument("--output", type=Path, default=ROOT / "configs" / "duplicate_links.csv")
    sub.add_parser("cross")
    args = parser.parse_args()
    {"embed": cmd_embed, "pairs": cmd_pairs, "rule": cmd_rule, "links": cmd_links, "cross": cmd_cross}[args.cmd](args)


if __name__ == "__main__":
    main()
