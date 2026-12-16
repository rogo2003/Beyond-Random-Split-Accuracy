"""Complete the configuration space: proxy-evaluate every (configuration, search seed) pair not yet in the
search cache, so that the true Pareto front of every seed is known (reviewer question: "why only NSGA-II?").

Same proxy, same cache and same code path as the search (search_runner.GenotypeCache / evaluate_genotype); the
proxy score is deterministic per (configuration, seed), so new and existing scores are consistent. Already
cached pairs are skipped, so the run can be interrupted and restarted at any time.

  python tools/complete_search_space.py --dataset tealeafbd

Writes: new lines appended to runs/<ds>/search/genotype_cache.jsonl (backed up once before the first write to
genotype_cache.before_exhaustive.jsonl), one history per seed in runs/<ds>/search/exhaustive/seed_<s>/, and a log
in runs/<ds>/search/exhaustive/progress.log. The original NSGA-II and random-search results are not touched.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    from config import SEARCH
    from search_runner import GenotypeCache, _save_run
    from search_space import enumerate_genotypes

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=["tea_leaf_disease", "tealeafbd", "sri_lankan"])
    args = parser.parse_args()

    search = ROOT / "runs" / args.dataset / "search"
    cache_path = search / "genotype_cache.jsonl"
    backup = search / "genotype_cache.before_exhaustive.jsonl"
    out_root = search / "exhaustive"
    out_root.mkdir(parents=True, exist_ok=True)
    log = (out_root / "progress.log").open("a", encoding="utf-8")

    def say(msg: str) -> None:
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    if not backup.exists():
        shutil.copy2(cache_path, backup)
        say(f"backup of the cache written to {backup.name}")

    manifest = ROOT / "data" / "manifests" / f"{args.dataset}.csv"
    genotypes = enumerate_genotypes()
    seeds = list(SEARCH.search_seeds)
    with GenotypeCache(cache_path) as cache:
        missing_total = sum(1 for s in seeds for g in genotypes if (s, g.genotype_id()) not in cache._entries)
        say(f"{args.dataset}: {len(genotypes)} configurations x {len(seeds)} seeds; {missing_total} pairs to evaluate")
        done, t0 = 0, time.time()
        for seed in seeds:
            history = []
            for i, g in enumerate(genotypes):
                new = (seed, g.genotype_id()) not in cache._entries
                result = cache.get_or_evaluate(g, manifest, seed)
                result.update({"algorithm": "exhaustive", "evaluation_index": i})
                history.append(result)
                if new:
                    done += 1
                    rate = (time.time() - t0) / done
                    say(f"seed {seed}: {g.genotype_id()} proxy F1 {result.get('proxy_macro_f1_median', float('nan')):.3f} | "
                        f"{done}/{missing_total} done, about {rate * (missing_total - done) / 3600:.1f} h left")
            frame = pd.DataFrame(history)
            frame.attrs["manifest"] = str(manifest)
            _save_run(frame, out_root / f"seed_{seed}", "exhaustive", seed)
            say(f"seed {seed} complete ({len(history)} configurations)")
    say("ALL DONE")


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this module
    main()
