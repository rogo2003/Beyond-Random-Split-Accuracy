"""Baseline-tuning sensitivity, step 2: proxy scores for the three baselines whose backbones are not in the search
space (ResNet-18, MobileNetV2, MobileViT-XXS), on the same 4 x 4 grid of resolutions and dropouts.

Same proxy and code path as the search (objectives.evaluate_genotype: 3 epochs on a class-stratified 30% training
subset, 3 repeats, median validation macro-F1; seeds derived from (configuration, search seed, repeat)), run for
the search seeds 11, 29 and 47. Validation data only. Proxy checkpoints are not saved, as in the search.

Scores go to a separate, resumable cache, audits/tau8/baseline_tuning/proxy_cache_<dataset>.jsonl; the search
cache in runs/ is not touched.

  python tools/baseline_proxy_extra.py --dataset tealeafbd             # run (restartable)
  python tools/baseline_proxy_extra.py --dataset tea_leaf_disease --verify
      # re-evaluate one cached search configuration and check that the score is reproduced exactly
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audits" / "tau8" / "baseline_tuning"
EXTRA_BACKBONES = ["resnet18", "mobilenet_v2", "mobilevit_xxs"]
SEEDS = [11, 29, 47]


@dataclass(frozen=True)
class BaselineGenotype:
    """Duck-typed stand-in for search_space.Genotype with a backbone outside the search space."""
    backbone: str
    resolution: int
    dropout: float
    width_factor: float = 1.0

    def to_dict(self) -> dict:
        return {"backbone": self.backbone, "width_factor": self.width_factor, "resolution": self.resolution,
                "dropout": self.dropout}

    def genotype_id(self) -> str:  # same format as Genotype.genotype_id, so seeds follow the same rule
        return f"{self.backbone}_r{self.resolution}_d{self.dropout:.1f}"


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from objectives import evaluate_genotype
    from search_space import DROPOUTS, RESOLUTIONS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["tea_leaf_disease", "tealeafbd", "sri_lankan"])
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    manifest = ROOT / "data" / "manifests" / f"{args.dataset}.csv"
    OUT.mkdir(parents=True, exist_ok=True)

    if args.verify:
        g = BaselineGenotype("ghostnet_100", 224, 0.2)
        cached = None
        for line in open(ROOT / "runs" / args.dataset / "search" / "genotype_cache.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["search_seed"] == 11 and r["genotype_id"] == g.genotype_id():
                cached = r["result"]
        new = evaluate_genotype(g, manifest, 11)
        print("cached repeats:", cached["proxy_macro_f1_repeats"])
        print("new repeats:   ", new["proxy_macro_f1_repeats"])
        print("cached params/flops:", cached["params_m"], cached["flops_m"], "new:", new["params_m"], new["flops_m"])
        same = all(abs(a - b) < 1e-9 for a, b in zip(cached["proxy_macro_f1_repeats"], new["proxy_macro_f1_repeats"]))
        print("REPRODUCED EXACTLY" if same else "DIFFERS (GPU nondeterminism?)")
        return

    cache_path = OUT / f"proxy_cache_{args.dataset}.jsonl"
    done = set()
    if cache_path.exists():
        for line in open(cache_path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                done.add((r["search_seed"], r["genotype_id"]))
    todo = [(s, BaselineGenotype(b, r, d)) for s in SEEDS for b in EXTRA_BACKBONES for r in RESOLUTIONS for d in DROPOUTS
            if (s, BaselineGenotype(b, r, d).genotype_id()) not in done]
    log = (OUT / f"progress_{args.dataset}.log").open("a", encoding="utf-8")

    def say(msg):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"{args.dataset}: {len(todo)} evaluations to run ({len(done)} already cached)")
    t0 = time.time()
    failures = 0
    with open(cache_path, "a", encoding="utf-8") as cache:
        for i, (seed, g) in enumerate(todo, 1):
            result = evaluate_genotype(g, manifest, seed)
            if result.get("build_failed"):
                # Not cached, so a restart retries it. Repeated failures usually mean the machine ran out of memory
                # (18 Nov: commit limit exhausted by other processes); stop instead of logging the whole grid as failed.
                failures += 1
                say(f"seed {seed}: {g.genotype_id()} FAILED, not cached: {result.get('error', '')}")
                if failures >= 3:
                    say("three failures in a row: stopping; fix the cause and restart (cached scores are kept)")
                    sys.exit(1)
                continue
            failures = 0
            cache.write(json.dumps({"search_seed": seed, "genotype_id": g.genotype_id(), "result": result}) + "\n")
            cache.flush()
            rate = (time.time() - t0) / i
            say(f"seed {seed}: {g.genotype_id()} proxy F1 {result.get('proxy_macro_f1_median', float('nan')):.3f}"
                f"{' BUILD FAILED: ' + result.get('error', '') if result.get('build_failed') else ''} | "
                f"{i}/{len(todo)}, about {rate * (len(todo) - i) / 3600:.1f} h left")
    say("ALL DONE")


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this module
    main()
