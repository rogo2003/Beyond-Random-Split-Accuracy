"""Equal-budget NSGA-II, random-search, and exhaustive configuration search."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from config import SEARCH
from objectives import evaluate_genotype
from pareto import drop_build_failed, extract_pareto_front, normalize_objectives
from run_context import write as write_run_context
from search_space import N_VAR, decode, enumerate_genotypes, genotype_bounds


def _hypervolume_curve(history: pd.DataFrame, objective_cols: List[str]) -> pd.DataFrame:
    """Normalized hypervolume after each of `history`'s rows, in row order.

    `evaluations` counts every attempt seen so far, including build failures,
    so it reflects the true search budget consumed (matching the equal-budget
    comparison the search module promises) rather than only successful
    evaluations. The non-dominated front is maintained incrementally: a new
    valid point either is dominated by the current front (front unchanged) or
    is added and removes any front members it dominates. This is exactly
    equivalent to recomputing `extract_pareto_front` from scratch at every
    prefix length (within one run's `history`, `genotype_id` never repeats, so
    the median-aggregation step `extract_pareto_front` would otherwise perform
    is a no-op here), but runs in O(budget * front_size) instead of O(budget^3)
    for the whole curve.
    """
    try:
        from pymoo.indicators.hv import HV
    except ImportError as exc:
        raise ImportError("pymoo is required for hypervolume computation") from exc
    hv = HV(ref_point=np.full(len(objective_cols), 1.1, dtype=float))
    front: List[np.ndarray] = []
    rows = []
    failed_mask = history["build_failed"].astype(bool) if "build_failed" in history else None
    objective_matrix = history[objective_cols].to_numpy(dtype=float)
    for budget in range(1, len(history) + 1):
        i = budget - 1
        is_failed = bool(failed_mask.iloc[i]) if failed_mask is not None else False
        candidate = objective_matrix[i]
        if not is_failed and np.all(np.isfinite(candidate)):
            dominated_by_front = any(
                np.all(f <= candidate) and np.any(f < candidate) for f in front
            )
            if not dominated_by_front:
                front = [f for f in front if not (np.all(candidate <= f) and np.any(candidate < f))]
                front.append(candidate)
        if front:
            normalized = normalize_objectives(
                pd.DataFrame(np.vstack(front), columns=objective_cols), objective_cols, SEARCH.objective_bounds
            )
            value = float(hv(normalized))
        else:
            value = 0.0
        rows.append({"evaluations": budget, "normalized_hypervolume": value})
    return pd.DataFrame(rows)


class GenotypeCache:
    """Disk-backed, append-only cache of `evaluate_genotype` results.

    `evaluate_genotype`'s result is a deterministic function of
    (genotype_id, search_seed) alone -- every seed it uses internally derives
    from `stable_seed(genotype_id, search_seed, repeat)`. So a genotype
    evaluated once, by any algorithm, on any prior (possibly interrupted) run
    against this cache file, never needs to be recomputed. This is what makes
    restarting an interrupted multi-hour/multi-day search resume quickly:
    NSGA-II is itself deterministic given its own `seed`, so re-running it
    from scratch after a crash replays the exact same sequence of proposed
    genotypes up to the point of interruption -- and every one of those is
    now a free cache hit instead of another 60-100s of GPU training.

    JSON Lines format: one record per line, flushed immediately after each
    write, so a process killed mid-write leaves at most one truncated final
    line (skipped on load) with everything before it intact.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: Dict[tuple, dict] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # tolerate a truncated last line from an interrupted run
                    self._entries[(record["search_seed"], record["genotype_id"])] = record["result"]
        self._handle = self.path.open("a", encoding="utf-8")

    def get_or_evaluate(self, genotype, manifest: Path, search_seed: int) -> dict:
        key = (search_seed, genotype.genotype_id())
        cached = self._entries.get(key)
        if cached is not None:
            return dict(cached)
        result = evaluate_genotype(genotype, manifest, search_seed)
        self._entries[key] = dict(result)
        self._handle.write(json.dumps({
            "search_seed": search_seed, "genotype_id": genotype.genotype_id(), "result": result,
        }) + "\n")
        self._handle.flush()
        return dict(result)

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "GenotypeCache":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def _require_matching_prior_run(output_dir: Path, expected: dict) -> dict | None:
    """A prior completed run's summary to resume from, or None if there isn't one.

    Raises instead of silently reusing a completed run whose recorded
    manifest/parameters (from its own `run_context.json`, which already
    captures the full config snapshot) differ from `expected` -- resuming
    would otherwise silently mix results from two different configurations
    under one seed's output directory.
    """
    context_path = output_dir / "run_context.json"
    summary_path = output_dir / "summary.json"
    if not context_path.exists() or not summary_path.exists():
        return None
    context = json.loads(context_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    search_config = context.get("config", {}).get("search", {})
    # Prefer a fixed SEARCH config field (e.g. population_size/generations for
    # nsga2) when one exists under that name; otherwise fall back to the
    # summary's own recorded value (e.g. random search's "evaluations", which
    # records the budget it was actually run with, not a config field).
    recorded = {"manifest": context.get("extra", {}).get("manifest")}
    for key in expected:
        if key == "manifest":
            continue
        recorded[key] = search_config.get(key, summary.get(key))
    mismatches = {}
    for k, v in expected.items():
        rec_val = recorded.get(k)
        if k == "manifest" and rec_val is not None and v is not None:
            if Path(rec_val).resolve() != Path(v).resolve():
                mismatches[k] = (rec_val, v)
        elif rec_val != v:
            mismatches[k] = (rec_val, v)
    if mismatches:
        raise ValueError(
            f"{output_dir} already contains a completed run whose recorded parameters differ "
            f"from this invocation: {mismatches}. Resuming would silently mix results from two "
            "different configurations. Delete this directory to force a fresh run, or match the "
            "original parameters exactly."
        )
    return summary


def _save_run(history: pd.DataFrame, output_dir: Path, algorithm: str, seed: int) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "full_search_history.csv"
    history.to_csv(history_path, index=False)
    valid = drop_build_failed(history)
    front = extract_pareto_front(valid, SEARCH.objectives, aggregate="median")
    front.to_csv(output_dir / "pareto_front.csv", index=False)
    hv = _hypervolume_curve(history.reset_index(drop=True), list(SEARCH.objectives))
    hv.to_csv(output_dir / "hypervolume_curve.csv", index=False)
    write_run_context(output_dir / "run_context.json", {
        "algorithm": algorithm, "search_seed": seed, "manifest": history.attrs.get("manifest"),
        "evaluations": len(history),
    })
    summary = {
        "algorithm": algorithm,
        "search_seed": seed,
        "evaluations": int(len(history)),
        "unique_configurations": int(history["genotype_id"].nunique()),
        "pareto_size": int(len(front)),
        "final_normalized_hypervolume": float(hv.iloc[-1]["normalized_hypervolume"]) if len(hv) else None,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return front


def run_random(manifest: Path, seed: int, budget: int, output_dir: Path, cache_path: Path | None = None) -> pd.DataFrame:
    genotypes = enumerate_genotypes()
    if budget > len(genotypes):
        raise ValueError(f"Budget {budget} exceeds the {len(genotypes)} unique configurations")
    prior = _require_matching_prior_run(output_dir, {"manifest": str(manifest), "evaluations": budget})
    if prior is not None:
        return pd.read_csv(output_dir / "pareto_front.csv")
    rng = np.random.default_rng(seed)
    order = rng.choice(len(genotypes), size=budget, replace=False)
    history = []
    with GenotypeCache(cache_path or output_dir / "genotype_cache.jsonl") as cache:
        for evaluation_index, idx in enumerate(order):
            result = cache.get_or_evaluate(genotypes[int(idx)], manifest, seed)
            result.update({"algorithm": "random", "evaluation_index": evaluation_index})
            history.append(result)
    frame = pd.DataFrame(history)
    frame.attrs["manifest"] = str(manifest)
    return _save_run(frame, output_dir, "random", seed)


def run_exhaustive(manifest: Path, seed: int, output_dir: Path, cache_path: Path | None = None) -> pd.DataFrame:
    prior = _require_matching_prior_run(output_dir, {"manifest": str(manifest)})
    if prior is not None:
        return pd.read_csv(output_dir / "pareto_front.csv")
    history = []
    with GenotypeCache(cache_path or output_dir / "genotype_cache.jsonl") as cache:
        for evaluation_index, genotype in enumerate(enumerate_genotypes()):
            result = cache.get_or_evaluate(genotype, manifest, seed)
            result.update({"algorithm": "exhaustive", "evaluation_index": evaluation_index})
            history.append(result)
    frame = pd.DataFrame(history)
    frame.attrs["manifest"] = str(manifest)
    return _save_run(frame, output_dir, "exhaustive", seed)


def run_nsga2(
    manifest: Path, seed: int, generations: int, pop_size: int, output_dir: Path, cache_path: Path | None = None
) -> pd.DataFrame:
    prior = _require_matching_prior_run(
        output_dir, {"manifest": str(manifest), "population_size": pop_size, "generations": generations}
    )
    if prior is not None:
        return pd.read_csv(output_dir / "pareto_front.csv")

    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.duplicate import ElementwiseDuplicateElimination
        from pymoo.core.problem import Problem
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.sampling.rnd import FloatRandomSampling
        from pymoo.optimize import minimize
    except ImportError as exc:
        raise ImportError("pymoo is required for NSGA-II search") from exc

    class ArchitectureDuplicateElimination(ElementwiseDuplicateElimination):
        def is_equal(self, a, b):
            return decode(a.X).genotype_id() == decode(b.X).genotype_id()

    class SearchProblem(Problem):
        def __init__(self, cache: GenotypeCache):
            xl, xu = genotype_bounds()
            super().__init__(n_var=N_VAR, n_obj=len(SEARCH.objectives), xl=xl, xu=xu)
            self.history: List[dict] = []
            self.cache: Dict[str, dict] = {}
            self._genotype_cache = cache

        def _evaluate(self, X, out, *args, **kwargs):
            matrix = np.zeros((len(X), len(SEARCH.objectives)), dtype=float)
            for i, vector in enumerate(X):
                genotype = decode(vector)
                gid = genotype.genotype_id()
                if gid not in self.cache:
                    result = self._genotype_cache.get_or_evaluate(genotype, manifest, seed)
                    result.update({
                        "algorithm": "nsga2",
                        "evaluation_index": len(self.history),
                        "generation_approx": len(self.history) // pop_size,
                    })
                    self.cache[gid] = result
                    self.history.append(result)
                matrix[i] = [self.cache[gid][name] for name in SEARCH.objectives]
            out["F"] = matrix

    with GenotypeCache(cache_path or output_dir / "genotype_cache.jsonl") as genotype_cache:
        problem = SearchProblem(genotype_cache)
        algorithm = NSGA2(
            pop_size=pop_size,
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(eta=20),
            eliminate_duplicates=ArchitectureDuplicateElimination(),
        )
        minimize(problem, algorithm, ("n_gen", generations), seed=seed, verbose=True)
        frame = pd.DataFrame(problem.history)
    frame.attrs["manifest"] = str(manifest)
    return _save_run(frame, output_dir, "nsga2", seed)


def compare_algorithms(manifest: Path, root: Path, seeds, generations: int, pop_size: int) -> pd.DataFrame:
    summaries = []
    for seed in seeds:
        # Shared across nsga2 and random for this seed: the same genotype at
        # the same search_seed produces the same result regardless of which
        # algorithm proposed it, so sharing the cache avoids re-evaluating a
        # genotype random search happens to also sample. It also means a
        # process killed partway through this multi-day run resumes near-
        # instantly up to the point of interruption on restart.
        cache_path = root / "genotype_cache.jsonl"
        nsga_out = root / "nsga2" / f"seed_{seed}"
        run_nsga2(manifest, seed, generations, pop_size, nsga_out, cache_path=cache_path)
        nsga_summary = json.loads((nsga_out / "summary.json").read_text())
        summaries.append(nsga_summary)
        # Random search receives exactly the same number of UNIQUE proxy
        # evaluations actually consumed by NSGA-II for this seed.
        random_out = root / "random" / f"seed_{seed}"
        run_random(manifest, seed, int(nsga_summary["unique_configurations"]), random_out, cache_path=cache_path)
        summaries.append(json.loads((random_out / "summary.json").read_text()))
    frame = pd.DataFrame(summaries)
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / "search_comparison.csv", index=False)
    aggregate = frame.groupby("algorithm")["final_normalized_hypervolume"].agg(["mean", "std", "median", "count"])
    aggregate.to_csv(root / "search_comparison_summary.csv")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--algorithm", choices=["nsga2", "random", "exhaustive", "compare"], default="compare")
    parser.add_argument("--seed", type=int, default=SEARCH.search_seeds[0])
    parser.add_argument("--generations", type=int, default=SEARCH.generations)
    parser.add_argument("--pop-size", type=int, default=SEARCH.population_size)
    parser.add_argument("--output", type=Path, default=SEARCH.checkpoint_dir)
    args = parser.parse_args()
    if args.algorithm == "nsga2":
        run_nsga2(args.manifest, args.seed, args.generations, args.pop_size, args.output)
    elif args.algorithm == "random":
        run_random(args.manifest, args.seed, args.generations * args.pop_size, args.output)
    elif args.algorithm == "exhaustive":
        run_exhaustive(args.manifest, args.seed, args.output)
    else:
        compare_algorithms(args.manifest, args.output, SEARCH.search_seeds, args.generations, args.pop_size)


if __name__ == "__main__":
    main()
