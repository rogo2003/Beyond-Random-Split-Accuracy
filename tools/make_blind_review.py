"""Blind second-reviewer sheet for the duplicate reviews (inter-rater agreement).

Draws a stratified random sample of already-reviewed pairs from the three
reviews (difference-hash bands, SSCD per-bin sample, SSCD individual review),
and writes a self-contained HTML form (thumbnails embedded) that shows only the
two images: no labels, splits, similarity scores or first-reviewer verdicts.
The reviewer's answers are exported from the page as CSV.

Outputs (audits/second_review/):
  blind_review.html   the form to send to the second reviewer
  answer_key.csv      blind_id -> source review, review_id, first verdict (do not send)

``score`` compares an exported CSV with the key: Cohen's kappa on
duplicate vs not (uncertain counts as not, as in the protocol), plus the
3-category agreement table.

``adjudicate`` writes a blind sheet (adjudication_review.html) with only the
pairs the two human reviewers disagreed on, renumbered and shuffled, for a
third reviewer who decides those pairs alone; ``resolve`` combines the human
consensus with the third reviewer's decisions into final_verdicts.csv and
scores the first review against it.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits" / "second_review"
SEED = 2027
ACCEPTED = {"duplicate", "near-duplicate"}


def _load_reviews() -> pd.DataFrame:
    hashes = pd.read_csv(ROOT / "audits" / "tau_sensitivity" / "band_review_verdicts.csv", keep_default_na=False)
    pairs = pd.read_csv(ROOT / "audits" / "tau_sensitivity" / "band_review_pairs.csv", keep_default_na=False)
    hashes = hashes.merge(pairs[["review_id", "a_path", "b_path"]], on="review_id")
    frames = [hashes.assign(source="hash_band_review")[["source", "review_id", "dataset", "a_path", "b_path", "verdict"]]]
    for name, source in (("review_pairs.csv", "sscd_sample"), ("individual_review.csv", "sscd_individual")):
        d = pd.read_csv(ROOT / "audits" / "embedding_pairs" / name, keep_default_na=False)
        frames.append(d.assign(source=source)[["source", "review_id", "dataset", "a_path", "b_path", "verdict"]])
    reviews = pd.concat(frames, ignore_index=True)
    # Tea_Leaf_Disease augmented copies are excluded from the study; do not ask about them.
    keep = ~(reviews["a_path"].str.contains(r"[\\/]image_0_\d+\.", regex=True)
             | reviews["b_path"].str.contains(r"[\\/]image_0_\d+\.", regex=True))
    return reviews[keep].reset_index(drop=True)


def _thumb(path: str, size: int = 380) -> str:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((size, size))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _render(sample: pd.DataFrame, path: Path, prefix: str, file_prefix: str, intro_note: str) -> None:
    rows = []
    for r in sample.itertuples(index=False):
        rows.append(
            f'<section class="pair" id="p{r.blind_id}"><h2>Pair {r.blind_id}</h2>'
            f'<div class="imgs"><img src="{_thumb(r.a_path)}" alt="image A of pair {r.blind_id}">'
            f'<img src="{_thumb(r.b_path)}" alt="image B of pair {r.blind_id}"></div>'
            '<fieldset>' + "".join(
                f'<label><input type="radio" name="v{r.blind_id}" value="{v}"> {t}</label>'
                for v, t in (("duplicate", "Duplicate (same capture)"),
                             ("near-duplicate", "Near-duplicate (same leaf, re-photographed)"),
                             ("distinct", "Distinct leaves"), ("uncertain", "Cannot decide")))
            + "</fieldset></section>")
    page = (PAGE.replace("__N__", str(len(sample))).replace("__ROWS__", "\n".join(rows))
            .replace("__PREFIX__", prefix).replace("__FILE__", file_prefix).replace("__NOTE__", intro_note))
    path.write_text(page, encoding="utf-8")


def cmd_make(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    reviews = _load_reviews()
    reviews["first_accepted"] = reviews["verdict"].isin(ACCEPTED)
    # Stratify by review source and first verdict so both classes are well represented.
    quota = {("hash_band_review", True): 15, ("hash_band_review", False): 15,
             ("sscd_sample", True): 15, ("sscd_sample", False): 15,
             ("sscd_individual", True): 20, ("sscd_individual", False): 20}
    picks = []
    for (source, accepted), n in quota.items():
        pool = reviews[(reviews["source"] == source) & (reviews["first_accepted"] == accepted)]
        picks.append(pool.iloc[rng.choice(len(pool), size=min(n, len(pool)), replace=False)])
    sample = pd.concat(picks).sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "blind_id", range(1, len(sample) + 1))
    sample[["blind_id", "source", "review_id", "dataset", "verdict"]].rename(
        columns={"verdict": "first_verdict"}).to_csv(OUT / "answer_key.csv", index=False)

    _render(sample, OUT / "blind_review.html", "blind-duplicate-review-v2:", "second_review_",
            "Please do not discuss pairs with the other reviewer until both have finished.")
    print(sample.groupby(["source", "first_accepted"]).size().to_string())
    print(f"wrote {OUT / 'blind_review.html'} ({len(sample)} pairs) and answer_key.csv")


def _kappa(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return po, ((po - pe) / (1 - pe) if pe < 1 else float("nan"))


def cmd_score(args) -> None:
    """Score one or more reviewer CSVs against each other and the first-pass review.

    Binary decision throughout: duplicate or near-duplicate vs not (uncertain counts as not).
    """
    key = pd.read_csv(OUT / "answer_key.csv", keep_default_na=False)
    table = key[["blind_id", "source", "review_id", "dataset", "first_verdict"]].copy()
    names = []
    for path in args.answers:
        answers = pd.read_csv(path, keep_default_na=False)
        name = answers["reviewer"].iloc[0] if "reviewer" in answers and len(answers) else Path(path).stem
        if name in names:
            raise ValueError(f"two answer files carry the same reviewer name {name!r}")
        names.append(name)
        table = table.merge(answers[["blind_id", "second_verdict"]].rename(columns={"second_verdict": name}),
                            on="blind_id", how="left")
        print(f"{name}: {answers['blind_id'].nunique()} of {len(key)} pairs answered")
    accepted = {c: table[c].isin(ACCEPTED) for c in ["first_verdict", *names]}
    answered = table[names].ne("").all(axis=1) & table[names].notna().all(axis=1)
    t, acc = table[answered], {c: v[answered] for c, v in accepted.items()}
    print(f"pairs answered by all reviewers: {len(t)}")
    rows = []
    for i, x in enumerate(names):
        po, k = _kappa(acc[x], acc["first_verdict"])
        rows.append({"pair": f"{x} vs first review", "agreement": round(po, 3), "kappa": round(k, 3)})
        for y in names[i + 1:]:
            po, k = _kappa(acc[x], acc[y])
            rows.append({"pair": f"{x} vs {y}", "agreement": round(po, 3), "kappa": round(k, 3)})
    print(pd.DataFrame(rows).to_string(index=False))
    if len(names) >= 2:
        human = pd.concat([acc[n] for n in names], axis=1)
        consensus = human.all(axis=1) | ~human.any(axis=1)
        ref = human.all(axis=1)[consensus]
        first = acc["first_verdict"][consensus]
        tp, fp = int((first & ref).sum()), int((first & ~ref).sum())
        fn, tn = int((~first & ref).sum()), int((~first & ~ref).sum())
        print(f"pairs where humans agree: {int(consensus.sum())}; first review vs human consensus: "
              f"TP={tp} FP={fp} FN={fn} TN={tn}; precision={tp / max(tp + fp, 1):.3f}, "
              f"recall={tp / max(tp + fn, 1):.3f}")
        disagree = t[~consensus.reindex(t.index, fill_value=True)]
        disagree.to_csv(OUT / "adjudication.csv", index=False)
        print(f"{len(disagree)} pairs where the human reviewers disagree -> adjudication.csv")
    table.to_csv(OUT / "agreement.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "kappa.csv", index=False)


def cmd_adjudicate(args) -> None:
    """Blind sheet with only the human-disagreement pairs, for a third reviewer."""
    disputed = pd.read_csv(OUT / "adjudication.csv", keep_default_na=False)
    reviews = _load_reviews()
    sample = disputed[["blind_id", "source", "review_id", "dataset"]].merge(
        reviews[["source", "review_id", "a_path", "b_path"]], on=["source", "review_id"], how="left")
    if sample["a_path"].isna().any():
        raise ValueError("some disputed pairs were not found in the review files")
    # Renumber and reshuffle so the sheet carries no trace of the first sheet's order.
    sample = sample.sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
    sample = sample.rename(columns={"blind_id": "original_blind_id"})
    sample.insert(0, "blind_id", range(1, len(sample) + 1))
    sample[["blind_id", "original_blind_id", "source", "review_id", "dataset"]].to_csv(
        OUT / "adjudication_key.csv", index=False)
    _render(sample, OUT / "adjudication_review.html", "blind-duplicate-adjudication-v1:", "adjudication_",
            "You are the third reviewer: please decide these pairs on your own, without consulting the other reviewers.")
    print(f"wrote {OUT / 'adjudication_review.html'} ({len(sample)} pairs) and adjudication_key.csv")


def cmd_resolve(args) -> None:
    """Final verdict per pair: human consensus, else the third reviewer's decision."""
    table = pd.read_csv(OUT / "agreement.csv", keep_default_na=False)
    names = [c for c in table.columns if c not in ("blind_id", "source", "review_id", "dataset", "first_verdict")]
    key = pd.read_csv(OUT / "adjudication_key.csv")
    third = pd.read_csv(args.answers, keep_default_na=False)
    third_name = third["reviewer"].iloc[0]
    third = third.merge(key, on="blind_id")[["original_blind_id", "second_verdict"]].rename(
        columns={"original_blind_id": "blind_id", "second_verdict": "third_verdict"})
    if len(third) != len(key):
        raise ValueError(f"third reviewer answered {len(third)} of {len(key)} adjudication pairs")
    table = table.merge(third, on="blind_id", how="left")
    acc = table[names].isin(ACCEPTED)
    agree = acc.all(axis=1) | ~acc.any(axis=1)
    table["final_accepted"] = np.where(agree, acc.all(axis=1), table["third_verdict"].isin(ACCEPTED))
    table["final_basis"] = np.where(agree, "consensus", "third_reviewer")
    table["third_reviewer"] = np.where(agree, "", third_name)
    table.to_csv(OUT / "final_verdicts.csv", index=False)
    first, ref = table["first_verdict"].isin(ACCEPTED), table["final_accepted"].astype(bool)
    tp, fp = int((first & ref).sum()), int((first & ~ref).sum())
    fn, tn = int((~first & ref).sum()), int((~first & ~ref).sum())
    print(f"third reviewer {third_name}: {int(table['third_verdict'].isin(ACCEPTED).sum())} of {len(key)} accepted")
    print(f"first review vs final (n={len(table)}): TP={tp} FP={fp} FN={fn} TN={tn}; "
          f"precision={tp / max(tp + fp, 1):.3f}, recall={tp / max(tp + fn, 1):.3f}")
    print("pairs where first review differs from final:")
    print(table[first != ref][["blind_id", "source", "review_id", "dataset", "first_verdict", "final_accepted",
                               "final_basis"]].to_string(index=False))


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind duplicate review</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--muted:#5d5d58;--card:#ffffff;--line:#d9d8d2;--accent:#2f6b3a}
@media (prefers-color-scheme: dark){:root{--bg:#161614;--fg:#ecebe6;--muted:#a5a49c;--card:#20201d;--line:#3a3a35;--accent:#7fbf8a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
main{max-width:900px;margin:0 auto;padding:16px}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;z-index:1;
display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header strong{margin-right:auto}button{font:inherit;padding:6px 14px;border:1px solid var(--accent);background:var(--accent);
color:#fff;border-radius:6px;cursor:pointer}
.pair{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin:14px 0}
.pair h2{font-size:15px;margin:0 0 8px;color:var(--muted)}
.imgs{display:grid;grid-template-columns:1fr 1fr;gap:8px}.imgs img{width:100%;height:auto;border-radius:6px;background:#888}
fieldset{border:0;padding:8px 0 0;margin:0;display:flex;flex-wrap:wrap;gap:6px 18px}
label{cursor:pointer}.intro{color:var(--muted)}
</style></head><body>
<header><strong>Blind duplicate review</strong><label>Reviewer name <input id="who" autocomplete="off" size="14"></label><span id="count">0 / __N__ answered</span><button id="dl">Download CSV</button></header>
<main>
<p class="intro">Each pair shows two photographs from the same public tea-leaf dataset. Decide whether they show the
<b>same capture</b> (duplicate), the <b>same physical leaf photographed again</b>, possibly moved, rotated, mirrored or
re-framed (near-duplicate), or <b>different leaves</b>. Judge by leaf shape, margin, lesions and damage, not by background.
Use "Cannot decide" when the images do not allow a decision. Answers are kept in this browser; when finished, press
<b>Download CSV</b> and send the file back. Enter your name first: answers are stored separately for each
name, so two reviewers can use the same computer. __NOTE__</p>
__ROWS__
</main>
<script>
const PREFIX = "__PREFIX__";
const who = document.getElementById("who");
const radios = document.querySelectorAll('input[type=radio]');
let saved = {};
function key(){ return PREFIX + who.value.trim().toLowerCase(); }
function load(){
  saved = {};
  if (who.value.trim()) { try { saved = JSON.parse(localStorage.getItem(key()) || "{}"); } catch (e) {} }
  radios.forEach(r => { r.checked = saved[r.name.slice(1)] === r.value; r.disabled = !who.value.trim(); });
  update();
}
try { who.value = sessionStorage.getItem("blind-review-name") || ""; } catch (e) {}
who.addEventListener("change", () => { try { sessionStorage.setItem("blind-review-name", who.value.trim()); } catch (e) {} load(); });
radios.forEach(r => r.addEventListener("change", () => {
  saved[r.name.slice(1)] = r.value;
  try { localStorage.setItem(key(), JSON.stringify(saved)); } catch (e) {}
  update();
}));
function update(){ document.getElementById("count").textContent = Object.keys(saved).length + " / __N__ answered"; }
document.getElementById("dl").addEventListener("click", () => {
  const name = who.value.trim();
  if (!name) { alert("Please enter your name first."); who.focus(); return; }
  const safe = name.replace(/[^A-Za-z0-9_-]+/g, "_").replace(/,/g, "");
  const rows = ["blind_id,second_verdict,reviewer"].concat(
    Object.keys(saved).sort((a,b)=>a-b).map(k => k + "," + saved[k] + "," + safe));
  const NL = String.fromCharCode(10);
  const blob = new Blob([rows.join(NL) + NL], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "__FILE__" + safe + ".csv"; a.click();
});
load();
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    score = sub.add_parser("score")
    score.add_argument("answers", type=Path, nargs="+", help="CSV(s) exported from blind_review.html, one per reviewer")
    sub.add_parser("adjudicate")
    resolve = sub.add_parser("resolve")
    resolve.add_argument("answers", type=Path, help="CSV exported from adjudication_review.html")
    args = parser.parse_args()
    {"make": cmd_make, "score": cmd_score, "adjudicate": cmd_adjudicate, "resolve": cmd_resolve}[args.cmd](args)


if __name__ == "__main__":
    main()
