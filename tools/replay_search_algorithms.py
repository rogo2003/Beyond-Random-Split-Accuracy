"""Compare multi-objective search algorithms on the completed configuration space (reviewer question: why only
NSGA-II?).

Once every (configuration, search seed) pair has a proxy score in runs/<ds>/search/genotype_cache.jsonl
(tools/complete_search_space.py), any search algorithm can be run by looking scores up instead of training: the proxy
score is a deterministic function of (configuration, seed), so a replayed run is exactly the run the algorithm would
have made with live evaluation. Every algorithm therefore sees identical scores (common random numbers).

Design (extends the NSGA-II vs random-search comparison of the article):
  * same problem as the search (search_runner.run_nsga2): three continuous genes decoded by rounding, objectives
    (validation error, parameters, FLOPs), duplicates eliminated on the decoded configuration where the algorithm
    supports it, the same SBX(0.9, 15) / PM(20) variation operators and random initial sampling;
  * same 8 seeds per dataset, the seed passed to every algorithm;
  * equal budget: each run stops after exactly as many unique configurations as NSGA-II evaluated for that seed and
    dataset (its full_search_history.csv);
  * same hypervolume: search_runner._hypervolume_curve (fixed normalization bounds, reference point 1.1);
  * ceiling: the hypervolume of all 176 configurations of the seed (the true front); each run is reported as a
    percentage of it.

Algorithms (standard implementations, pymoo 0.6.2; Optuna for TPE if installed):
  nsga2     NSGA-II (Deb et al. 2002)               - replayed for validation and as the reference
  random    random search, the original seeded order - replayed for validation
  nsga3     NSGA-III (Deb & Jain 2014), 15 Das-Dennis reference directions (3 objectives, 4 partitions)
  moead     MOEA/D (Zhang & Li 2007), same reference directions, 10 neighbours. pymoo's MOEA/D has no duplicate
            elimination: on the 176-configuration space it keeps proposing configurations it has already evaluated
            (these cost no budget) and reaches the generation cap after 27-40 unique configurations (39% of the
            budget). Kept as a sensitivity result.
  moead_dr  MOEA/D with duplicate rejection: identical, except that an offspring whose decoded configuration was
            already evaluated is replaced before evaluation (re-mating, then random-reset mutation, then a random
            unevaluated configuration; see moead_duplicate_rejection), so the run spends its full unique-evaluation
            budget. Replaces moead in the main comparison; the origin of its offspring is reported.
  smsemoa   SMS-EMOA (Beume et al. 2007)
  agemoea   AGE-MOEA (Panichella 2019)
  motpe     multi-objective TPE (Ozaki et al. 2020; optuna.samplers.TPESampler), categorical encoding

Usage:
  python tools/replay_search_algorithms.py validate           # NSGA-II and random replays reproduce the original runs
  python tools/replay_search_algorithms.py run                # all algorithms, all datasets and seeds (needs a complete cache)
  python tools/replay_search_algorithms.py stats              # Friedman + Holm-Wilcoxon vs random, % of ceiling
Outputs: audits/tau8/search_algorithms/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import SEARCH  # noqa: E402
from search_runner import _hypervolume_curve  # noqa: E402
from search_space import N_VAR, decode, enumerate_genotypes, genotype_bounds  # noqa: E402

DATASETS = ["tea_leaf_disease", "tealeafbd", "sri_lankan"]
OUT = ROOT / "audits" / "tau8" / "search_algorithms"
ALGORITHMS = ["nsga2", "random", "nsga3", "moead", "moead_dr", "smsemoa", "agemoea", "motpe"]
LAST_RUN_INFO: dict = {}  # offspring origins of the last moead_dr run (written to runs.csv)
MOEAD_RETRIES = 100  # re-matings per offspring before a duplicate is accepted (it then costs no budget)
MAX_GENERATIONS = 500  # safety cap; a run that cannot reach its budget is reported with fewer evaluations


class MissingEvaluation(KeyError):
    pass


# ------------------------------------------------------------------ cache and problem
def load_cache(ds: str) -> dict:
    entries = {}
    for line in open(ROOT / "runs" / ds / "search" / "genotype_cache.jsonl", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # a truncated last line while the space is still being completed
        entries[(int(r["search_seed"]), r["genotype_id"])] = r["result"]
    return entries


class Recorder:
    """Looks scores up in the cache and records the unique configurations in order of first evaluation."""

    def __init__(self, cache: dict, seed: int):
        self.cache, self.seed = cache, seed
        self.history: list[dict] = []
        self.seen: dict[str, np.ndarray] = {}

    def objectives(self, genotype) -> np.ndarray:
        gid = genotype.genotype_id()
        if gid not in self.seen:
            result = self.cache.get((self.seed, gid))
            if result is None:
                raise MissingEvaluation(f"no cached proxy score for {gid}, seed {self.seed}")
            self.seen[gid] = np.array([result[name] for name in SEARCH.objectives], dtype=float)
            self.history.append(dict(result, genotype_id=gid, evaluation_index=len(self.history)))
        return self.seen[gid]


def make_problem(recorder: Recorder):
    from pymoo.core.problem import Problem

    class CachedSearchProblem(Problem):
        def __init__(self):
            xl, xu = genotype_bounds()
            super().__init__(n_var=N_VAR, n_obj=len(SEARCH.objectives), xl=xl, xu=xu)

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"] = np.vstack([recorder.objectives(decode(x)) for x in X])

    return CachedSearchProblem()


def duplicate_elimination():
    from pymoo.core.duplicate import ElementwiseDuplicateElimination

    class ArchitectureDuplicateElimination(ElementwiseDuplicateElimination):
        def is_equal(self, a, b):
            return decode(a.X).genotype_id() == decode(b.X).genotype_id()

    return ArchitectureDuplicateElimination()


def moead_duplicate_rejection(is_new, **kwargs):
    """MOEA/D (pymoo 0.6.2 MOEAD._next) with duplicate rejection, so that it spends its unique-evaluation budget.

    An offspring whose decoded configuration was already evaluated is replaced, in this order:
      1. re-mating (neighbourhood selection, SBX, PM as in MOEA/D), up to MOEAD_RETRIES times;
      2. random-reset mutation of one gene of the offspring (a standard mutation for integer genes), up to
         MOEAD_RETRIES times;
      3. a configuration drawn uniformly from those not yet evaluated (random immigrant).
    Steps 2 and 3 are needed because the 15-member population converges on this 176-configuration space and
    re-mating of near-identical parents rounds to configurations already seen. The counts of offspring produced by
    each step are recorded (``origin_counts``) and reported. Replacement and the ideal-point update are unchanged."""
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.core.individual import Individual

    xl, xu = genotype_bounds()
    all_x = [np.array([g.backbone_idx, g.resolution_idx, g.dropout_idx], dtype=float) for g in enumerate_genotypes()]

    class MOEADDuplicateRejection(MOEAD):
        def _setup(self, problem, **kw):
            super()._setup(problem, **kw)
            self.origin_counts = {"mating": 0, "reset_mutation": 0, "immigrant": 0}

        def _offspring(self, k, pop):
            for _ in range(MOEAD_RETRIES + 1):
                P = self.selection.do(self.problem, pop, 1, self.mating.crossover.n_parents,
                                      neighbors=[self.neighbors[k]], random_state=self.random_state)
                off = self.random_state.choice(self.mating.do(self.problem, pop, 1, parents=P, n_max_iterations=1,
                                                              random_state=self.random_state))
                if is_new(off.X):
                    return off, "mating"
            base = np.round(np.clip(off.X, xl, xu))
            for _ in range(MOEAD_RETRIES):
                x = base.copy()
                gene = self.random_state.integers(len(x))
                x[gene] = self.random_state.integers(int(xl[gene]), int(xu[gene]) + 1)
                if is_new(x):
                    return Individual(X=x), "reset_mutation"
            unseen = [x for x in all_x if is_new(x)]
            if not unseen:  # the whole space is evaluated; the duplicate costs no budget
                return off, "mating"
            return Individual(X=unseen[self.random_state.integers(len(unseen))].copy()), "immigrant"

        def _next(self):
            pop = self.pop
            for k in self.random_state.permutation(len(pop)):
                off, origin = self._offspring(k, pop)
                self.origin_counts[origin] += 1
                off = yield off
                self.ideal = np.min(np.vstack([self.ideal, off.F]), axis=0)
                self._replace(k, off)

    return MOEADDuplicateRejection(**kwargs)


def build_algorithm(name: str, recorder: "Recorder | None" = None):
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.util.ref_dirs import get_reference_directions

    ops = dict(sampling=FloatRandomSampling(), crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20))
    pop = SEARCH.population_size
    ref_dirs = get_reference_directions("das-dennis", len(SEARCH.objectives), n_partitions=4)  # 15 directions
    if name == "nsga2":
        from pymoo.algorithms.moo.nsga2 import NSGA2
        return NSGA2(pop_size=pop, eliminate_duplicates=duplicate_elimination(), **ops)
    if name == "nsga3":
        from pymoo.algorithms.moo.nsga3 import NSGA3
        return NSGA3(ref_dirs=ref_dirs, pop_size=pop, eliminate_duplicates=duplicate_elimination(), **ops)
    if name == "moead":
        from pymoo.algorithms.moo.moead import MOEAD
        return MOEAD(ref_dirs=ref_dirs, n_neighbors=10, prob_neighbor_mating=0.9, **ops)
    if name == "moead_dr":
        return moead_duplicate_rejection(lambda x: decode(x).genotype_id() not in recorder.seen,
                                         ref_dirs=ref_dirs, n_neighbors=10, prob_neighbor_mating=0.9, **ops)
    if name == "smsemoa":
        from pymoo.algorithms.moo.sms import SMSEMOA
        return SMSEMOA(pop_size=pop, eliminate_duplicates=duplicate_elimination(), **ops)
    if name == "agemoea":
        from pymoo.algorithms.moo.age import AGEMOEA
        return AGEMOEA(pop_size=pop, eliminate_duplicates=duplicate_elimination(), **ops)
    raise ValueError(name)


# ------------------------------------------------------------------ one run
def run_pymoo(name: str, cache: dict, seed: int, budget: int | None, n_gen: int | None = None) -> list[dict]:
    """Standard pymoo ask/tell loop (algorithm.setup / next). Stops at `budget` unique configurations, or after
    exactly `n_gen` generations when given (used to reproduce the original NSGA-II runs)."""
    recorder = Recorder(cache, seed)
    problem = make_problem(recorder)
    algorithm = build_algorithm(name, recorder)
    algorithm.setup(problem, termination=("n_gen", n_gen or MAX_GENERATIONS), seed=seed, verbose=False)
    while algorithm.has_next():
        algorithm.next()
        if budget is not None and len(recorder.history) >= budget:
            break
    recorder.origin_counts = getattr(algorithm, "origin_counts", None)
    LAST_RUN_INFO.clear()
    if recorder.origin_counts is not None:
        LAST_RUN_INFO.update(recorder.origin_counts)
    return recorder.history[:budget] if budget is not None else recorder.history


def run_random(cache: dict, seed: int, budget: int) -> list[dict]:
    """The original random search: a seeded order of distinct configurations (search_runner.run_random)."""
    recorder = Recorder(cache, seed)
    genotypes = enumerate_genotypes()
    order = np.random.default_rng(seed).choice(len(genotypes), size=budget, replace=False)
    for idx in order:
        recorder.objectives(genotypes[int(idx)])
    return recorder.history


def run_motpe(cache: dict, seed: int, budget: int) -> list[dict]:
    """Multi-objective TPE (optuna TPESampler, default settings, seeded), on the natural categorical encoding.
    Repeated suggestions are answered from the cache and do not use budget."""
    import optuna
    from search_space import BACKBONES, DROPOUTS, RESOLUTIONS
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    recorder = Recorder(cache, seed)
    by_id = {g.genotype_id(): g for g in enumerate_genotypes()}
    study = optuna.create_study(directions=["minimize"] * len(SEARCH.objectives),
                                sampler=optuna.samplers.TPESampler(seed=seed))

    def objective(trial):
        b = trial.suggest_categorical("backbone", BACKBONES)
        r = trial.suggest_categorical("resolution", RESOLUTIONS)
        d = trial.suggest_categorical("dropout", DROPOUTS)
        return tuple(recorder.objectives(by_id[f"{b}_r{r}_d{d:.1f}"]))

    for _ in range(budget * 20):  # safety cap on trials
        if len(recorder.history) >= budget:
            break
        study.optimize(objective, n_trials=1)
    return recorder.history[:budget]


def hypervolume(history: list[dict]) -> tuple[float, pd.DataFrame]:
    frame = pd.DataFrame(history)
    curve = _hypervolume_curve(frame.reset_index(drop=True), list(SEARCH.objectives))
    return float(curve.iloc[-1]["normalized_hypervolume"]), curve


def nsga2_budget(ds: str, seed: int) -> int:
    return len(pd.read_csv(ROOT / "runs" / ds / "search" / "nsga2" / f"seed_{seed}" / "full_search_history.csv"))


def ceiling(cache: dict, seed: int) -> float | None:
    """Hypervolume of all configurations of the seed (the true front), if all are cached."""
    genotypes = enumerate_genotypes()
    if any((seed, g.genotype_id()) not in cache for g in genotypes):
        return None
    recorder = Recorder(cache, seed)
    for g in genotypes:
        recorder.objectives(g)
    return hypervolume(recorder.history)[0]


# ------------------------------------------------------------------ commands
def cmd_validate(args) -> None:
    """The replayed NSGA-II (8 generations) and random search must reproduce the original runs exactly."""
    rows = []
    for ds in args.datasets:
        cache = load_cache(ds)
        for seed in SEARCH.search_seeds:
            for alg in ("nsga2", "random"):
                orig = pd.read_csv(ROOT / "runs" / ds / "search" / alg / f"seed_{seed}" / "full_search_history.csv")
                summ = json.loads((ROOT / "runs" / ds / "search" / alg / f"seed_{seed}" / "summary.json").read_text())
                hist = (run_pymoo("nsga2", cache, seed, None, n_gen=SEARCH.generations) if alg == "nsga2"
                        else run_random(cache, seed, len(orig)))
                same_order = [h["genotype_id"] for h in hist] == orig["genotype_id"].tolist()
                hv = hypervolume(hist)[0]
                rows.append({"dataset": ds, "seed": seed, "algorithm": alg, "evaluations_original": len(orig),
                             "evaluations_replay": len(hist), "same_sequence": same_order,
                             "hv_original": summ["final_normalized_hypervolume"], "hv_replay": hv,
                             "hv_equal": abs(hv - summ["final_normalized_hypervolume"]) < 1e-12})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "replay_validation.csv", index=False)
    ok = out.same_sequence.all() and out.hv_equal.all()
    print(out.groupby(["dataset", "algorithm"])[["same_sequence", "hv_equal"]].all().to_string())
    print("VALIDATION PASSED" if ok else "VALIDATION FAILED - see replay_validation.csv")


def cmd_run(args) -> None:
    algorithms = [a for a in args.algorithms if a != "motpe" or _has_optuna()]
    if "motpe" in args.algorithms and "motpe" not in algorithms:
        print("optuna is not installed: multi-objective TPE skipped")
    rows = []
    for ds in args.datasets:
        cache = load_cache(ds)
        for seed in SEARCH.search_seeds:
            budget = nsga2_budget(ds, seed)
            top = ceiling(cache, seed)
            if top is None and not args.allow_incomplete:
                raise SystemExit(f"{ds} seed {seed}: the configuration space is not complete yet "
                                 "(run tools/complete_search_space.py, or pass --allow-incomplete for a test)")
            for alg in algorithms:
                try:
                    hist = (run_random(cache, seed, budget) if alg == "random" else
                            run_motpe(cache, seed, budget) if alg == "motpe" else run_pymoo(alg, cache, seed, budget))
                except MissingEvaluation as exc:
                    rows.append({"dataset": ds, "seed": seed, "algorithm": alg, "budget": budget, "evaluations": None,
                                 "hv": None, "ceiling_hv": top, "pct_ceiling": None, "note": f"missing: {exc}"})
                    continue
                hv, curve = hypervolume(hist)
                d = OUT / ds / alg / f"seed_{seed}"
                d.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(hist).to_csv(d / "history.csv", index=False)
                curve.to_csv(d / "hypervolume_curve.csv", index=False)
                note = (";".join(f"{k}={v}" for k, v in LAST_RUN_INFO.items()) if alg == "moead_dr" else "")
                rows.append({"dataset": ds, "seed": seed, "algorithm": alg, "budget": budget, "evaluations": len(hist),
                             "hv": hv, "ceiling_hv": top, "pct_ceiling": 100 * hv / top if top else None, "note": note})
            print(f"{ds} seed {seed}: budget {budget}, ceiling {top}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)
    print(f"wrote {OUT / 'runs.csv'}")


def cmd_stats(args) -> None:
    """Friedman test over the 24 (dataset, seed) blocks, Holm-corrected Wilcoxon signed-rank tests of each algorithm
    against random search, Kendall's W, and the percentage of the ceiling reached."""
    from scipy.stats import friedmanchisquare, wilcoxon
    all_runs = pd.read_csv(OUT / "runs.csv").dropna(subset=["hv"])
    # Main family: MOEA/D with duplicate rejection (full budget). Sensitivity: the original pymoo MOEA/D instead.
    for excluded, suffix in (("moead", ""), ("moead_dr", "_original_moead")):
        if excluded in set(all_runs.algorithm) or suffix == "":
            _stats_family(all_runs[all_runs.algorithm != excluded], suffix)


def _stats_family(runs: pd.DataFrame, suffix: str) -> None:
    from scipy.stats import friedmanchisquare, wilcoxon
    wide = runs.pivot_table(index=["dataset", "seed"], columns="algorithm", values="hv").dropna(axis=1)
    algs = list(wide.columns)
    stat, p = friedmanchisquare(*[wide[a] for a in algs])
    n, k = wide.shape
    kendall_w = stat / (n * (k - 1))
    rows = []
    for a in algs:
        if a == "random":
            continue
        diff = wide[a] - wide["random"]
        p_two = wilcoxon(wide[a], wide["random"], zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
        rows.append({"algorithm": a, "median_hv_minus_random": float(diff.median()),
                     "n_better": int((diff > 0).sum()), "n_worse": int((diff < 0).sum()), "p": float(p_two)})
    res = pd.DataFrame(rows).sort_values("p")
    m = len(res)  # Holm step-down
    adj, running = [], 0.0
    for i, pv in enumerate(res.p):
        running = max(running, min(1.0, (m - i) * pv))
        adj.append(running)
    res["p_holm"] = adj
    pct = runs.groupby("algorithm").pct_ceiling.agg(["median", "min", "max"]).reset_index()
    res = res.merge(pct, on="algorithm", how="left")
    summary = {"blocks": int(n), "algorithms": algs, "friedman_chi2": float(stat), "friedman_p": float(p),
               "kendall_w": float(kendall_w),
               "pct_ceiling_random": runs[runs.algorithm == "random"].pct_ceiling.describe().to_dict()}
    res = res.merge(runs.groupby("algorithm").apply(lambda g: float((g.evaluations / g.budget).median()),
                                                    include_groups=False).rename("budget_use_median").reset_index(),
                    on="algorithm", how="left")
    res.to_csv(OUT / f"stats_vs_random{suffix}.csv", index=False)
    (OUT / f"stats_summary{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(res.round(4).to_string(index=False))


def _has_optuna() -> bool:
    try:
        import optuna  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "run", "stats"):
        p = sub.add_parser(name)
        p.add_argument("--datasets", nargs="+", default=DATASETS)
        if name == "run":
            p.add_argument("--algorithms", nargs="+", default=ALGORITHMS, choices=ALGORITHMS)
            p.add_argument("--allow-incomplete", action="store_true",
                           help="Test before the space is complete: runs needing an uncached score are reported as missing")
    args = parser.parse_args()
    {"validate": cmd_validate, "run": cmd_run, "stats": cmd_stats}[args.cmd](args)


if __name__ == "__main__":
    main()
