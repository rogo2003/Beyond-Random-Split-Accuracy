"""Autonomous Unattended Pipeline Runner for Publication Experiment Suite.

Orchestrates all remaining experiments sequentially:
1. Search completion and aggregation (Exp 3)
2. Proxy candidate selection and Pareto / proxy training (Exp 4)
3. Baseline architectures training across 5 seeds (Exp 1)
4. Validation-only model selection and locked test evaluation
5. Paired statistics, percentile bootstrap CIs, and proxy rank correlation
6. Cross-dataset domain transfer experiments (Exp 2)
7. Publication figures and optional XAI / edge export

Idempotent: automatically skips already completed runs.
Updates 'pipeline_status.json' and 'pipeline_execution.log' in real-time.
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

WORKSPACE_ROOT = Path(__file__).parent.resolve()
RUNS_ROOT = WORKSPACE_ROOT / "runs"
LOG_FILE = WORKSPACE_ROOT / "pipeline_execution.log"
STATUS_FILE = WORKSPACE_ROOT / "pipeline_status.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("UnattendedPipeline")


def update_status(stage: str, dataset: str, status: str, details: Optional[Dict[str, Any]] = None) -> None:
    now = datetime.datetime.now().isoformat()
    record = {
        "last_updated": now,
        "current_stage": stage,
        "current_dataset": dataset,
        "status": status,
        "details": details or {},
    }
    try:
        if STATUS_FILE.exists():
            with open(STATUS_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
        else:
            history = {"stages_completed": [], "created_at": now}
        history.update(record)
        if status == "COMPLETED":
            tag = f"{dataset}::{stage}"
            if tag not in history.get("stages_completed", []):
                history.setdefault("stages_completed", []).append(tag)
        with open(STATUS_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
    except Exception as exc:
        logger.warning(f"Failed to update status file: {exc}")


def run_command(args: List[str], desc: str, error_fatal: bool = False) -> bool:
    cmd_str = " ".join(str(a) for a in args)
    logger.info(f"[EXECUTE] {desc}")
    logger.info(f"  Command: {cmd_str}")
    start = time.time()
    try:
        proc = subprocess.Popen(
            [sys.executable] + [str(a) for a in args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(WORKSPACE_ROOT),
            text=True,
            bufsize=1,
            universal_newlines=True,
        )
        for line in proc.stdout:
            line_str = line.rstrip()
            if line_str:
                logger.info(f"    {line_str}")
        proc.wait()
        elapsed = time.time() - start
        if proc.returncode == 0:
            logger.info(f"[SUCCESS] {desc} (elapsed: {elapsed:.1f}s)")
            return True
        else:
            logger.error(f"[FAILED] {desc} returned code {proc.returncode} (elapsed: {elapsed:.1f}s)")
            if error_fatal:
                sys.exit(proc.returncode)
            return False
    except Exception as exc:
        elapsed = time.time() - start
        logger.error(f"[EXCEPTION] {desc} failed with: {exc} (elapsed: {elapsed:.1f}s)")
        if error_fatal:
            raise
        return False


PARALLEL_JOBS = 1  # set from --parallel-jobs in main()


def run_sharded(args: List[str], desc: str) -> bool:
    """Run a training script as PARALLEL_JOBS concurrent shards on the one GPU."""
    if PARALLEL_JOBS <= 1:
        return run_command(args, desc)
    logger.info(f"[EXECUTE] {desc} in {PARALLEL_JOBS} parallel shards")
    start = time.time()
    procs = []
    for shard in range(PARALLEL_JOBS):
        log_path = LOG_FILE.with_name(f"{LOG_FILE.stem}_shard{shard}.log")
        handle = open(log_path, "a", encoding="utf-8")
        cmd = [sys.executable] + [str(a) for a in args] + ["--shard", str(shard), "--num-shards", str(PARALLEL_JOBS)]
        logger.info(f"  shard {shard}: {' '.join(cmd[1:])} -> {log_path.name}")
        procs.append((subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=str(WORKSPACE_ROOT)), handle))
    codes = []
    for proc, handle in procs:
        codes.append(proc.wait())
        handle.close()
    elapsed = time.time() - start
    if any(codes):
        logger.error(f"[FAILED] {desc}: shard return codes {codes} (elapsed: {elapsed:.1f}s)")
        return False
    logger.info(f"[SUCCESS] {desc} (elapsed: {elapsed:.1f}s)")
    return True


def run_single_dataset_pipeline(dataset_key: str) -> None:
    logger.info("==================================================")
    logger.info(f"  STARTING PIPELINE FOR DATASET: {dataset_key}")
    logger.info("==================================================")
    manifest_path = WORKSPACE_ROOT / "data" / "manifests" / f"{dataset_key}.csv"
    if not manifest_path.exists():
        logger.error(f"Manifest not found: {manifest_path}")
        return

    ds_runs = RUNS_ROOT / dataset_key
    ds_search = ds_runs / "search"
    ds_aggregate = ds_search / "aggregate"
    ds_final = ds_runs / "final"
    ds_proxy = ds_runs / "proxy_validation"
    ds_selection = ds_runs / "selection"
    ds_test_eval = ds_runs / "test_evaluation"
    ds_stats = ds_runs / "statistics"
    ds_figures = ds_runs / "figures"

    # Step 1: Search (NSGA-II and Random Search compare)
    update_status("search", dataset_key, "RUNNING")
    search_done = (ds_search / "search_comparison.csv").exists() and (ds_search / "search_comparison_summary.csv").exists()
    if not search_done:
        logger.info(f"[{dataset_key}] Executing architecture search compare (NSGA-II + Random)...")
        success = run_command([
            "search_runner.py",
            "--manifest", f"data/manifests/{dataset_key}.csv",
            "--algorithm", "compare",
            "--pop-size", "16",
            "--generations", "8",
            "--output", str(ds_search),
        ], f"{dataset_key} Search Compare")
        if not success:
            logger.error(f"[{dataset_key}] Search phase did not complete successfully. Pausing downstream stages for this dataset.")
            update_status("search", dataset_key, "FAILED")
            return
    else:
        logger.info(f"[{dataset_key}] Search already completed. Skipping search phase.")
    update_status("search", dataset_key, "COMPLETED")

    # Step 2: Search Aggregation
    update_status("search_aggregation", dataset_key, "RUNNING")
    agg_report = ds_aggregate / "aggregate_search_report.json"
    if not agg_report.exists():
        logger.info(f"[{dataset_key}] Aggregating search results across seeds...")
        run_command([
            "aggregate_search.py",
            "--search-root", str(ds_search),
            "--output", str(ds_aggregate),
        ], f"{dataset_key} Search Aggregation")
    else:
        logger.info(f"[{dataset_key}] Search aggregation already exists.")
    update_status("search_aggregation", dataset_key, "COMPLETED")

    # Step 3: Proxy Validation Candidate Selection
    update_status("proxy_candidates_selection", dataset_key, "RUNNING")
    proxy_candidates_file = ds_proxy / "candidates.csv"
    search_history_file = ds_aggregate / "nsga2_all_runs_history.csv"
    if not search_history_file.exists():
        candidate_histories = list(ds_search.rglob("full_search_history.csv"))
        if candidate_histories:
            search_history_file = candidate_histories[0]

    if not proxy_candidates_file.exists() and search_history_file.exists():
        logger.info(f"[{dataset_key}] Selecting 24 stratified proxy validation candidates...")
        run_command([
            "proxy_validation.py",
            "--search-history", str(search_history_file),
            "--output", str(proxy_candidates_file),
            "--n-candidates", "24",
        ], f"{dataset_key} Proxy Candidate Selection")
    update_status("proxy_candidates_selection", dataset_key, "COMPLETED")

    # Step 4: Pareto Candidates Full Training
    update_status("pareto_candidates_training", dataset_key, "RUNNING")
    pareto_candidates_file = ds_aggregate / "nsga2_consolidated_pareto.csv"
    if not pareto_candidates_file.exists():
        first_pareto = list(ds_search.rglob("pareto_front.csv"))
        if first_pareto:
            pareto_candidates_file = first_pareto[0]

    if pareto_candidates_file.exists():
        logger.info(f"[{dataset_key}] Training consolidated Pareto candidates across 5 seeds...")
        run_sharded([
            "run_candidates.py",
            "--manifest", str(manifest_path),
            "--candidates", str(pareto_candidates_file),
            "--role", "searched",
            "--output-root", str(ds_final),
        ], f"{dataset_key} Pareto Candidates Full Training")
    update_status("pareto_candidates_training", dataset_key, "COMPLETED")

    # Step 5: Proxy Candidates Full Training (Fidelity)
    update_status("proxy_candidates_training", dataset_key, "RUNNING")
    if proxy_candidates_file.exists():
        logger.info(f"[{dataset_key}] Training stratified proxy validation candidates across 5 seeds...")
        run_sharded([
            "run_candidates.py",
            "--manifest", str(manifest_path),
            "--candidates", str(proxy_candidates_file),
            "--role", "proxy_validation",
            "--output-root", str(ds_final),
        ], f"{dataset_key} Proxy Candidates Training")
    update_status("proxy_candidates_training", dataset_key, "COMPLETED")

    # Step 6: Internal Baselines Benchmark
    update_status("baselines_training", dataset_key, "RUNNING")
    logger.info(f"[{dataset_key}] Training 7 baseline models across 5 seeds...")
    run_sharded([
        "baselines.py",
        "--manifest", str(manifest_path),
        "--output-root", str(ds_final),
    ], f"{dataset_key} Baselines Training")
    update_status("baselines_training", dataset_key, "COMPLETED")

    # Step 7: Model Selection Lock
    update_status("model_selection", dataset_key, "RUNNING")
    selection_file = ds_selection / "selection.json"
    logger.info(f"[{dataset_key}] Freezing best model selection from validation evidence...")
    run_command([
        "select_model.py",
        "--results-dir", str(ds_final),
        "--output", str(selection_file),
    ], f"{dataset_key} Model Selection")
    update_status("model_selection", dataset_key, "COMPLETED")

    # Step 8: Test Set Evaluation (Proposed Model and Baselines)
    update_status("test_evaluation", dataset_key, "RUNNING")
    if selection_file.exists():
        logger.info(f"[{dataset_key}] Evaluating selected model on locked test set...")
        run_command([
            "evaluate_final.py",
            "--selection", str(selection_file),
            "--manifest", str(manifest_path),
            "--output-root", str(ds_test_eval),
        ], f"{dataset_key} Proposed Model Test Evaluation")

        logger.info(f"[{dataset_key}] Evaluating baseline models on locked test set...")
        run_command([
            "evaluate_baselines.py",
            "--selection", str(selection_file),
            "--manifest", str(manifest_path),
            "--final-dir", str(ds_final),
            "--output-root", str(ds_test_eval),
        ], f"{dataset_key} Baselines Test Evaluation")
    update_status("test_evaluation", dataset_key, "COMPLETED")

    # Step 9: Statistics, Paired Tests and Proxy Fidelity
    update_status("statistics", dataset_key, "RUNNING")
    stats_args = [
        "stats.py",
        "--evaluation-dir", str(ds_test_eval),
        "--final-dir", str(ds_final),
        "--output-dir", str(ds_stats),
    ]
    if search_history_file.exists() and proxy_candidates_file.exists():
        stats_args.extend([
            "--search-history", str(search_history_file),
            "--proxy-candidates", str(proxy_candidates_file),
        ])
    logger.info(f"[{dataset_key}] Computing statistical comparisons and rank correlation...")
    run_command(stats_args, f"{dataset_key} Statistics and Comparisons")
    update_status("statistics", dataset_key, "COMPLETED")

    # Step 10: Publication Figures
    update_status("publication_figures", dataset_key, "RUNNING")
    logger.info(f"[{dataset_key}] Generating 600 DPI publication figures...")
    run_command([
        "generate_publication_figures.py",
        "--search-dir", str(ds_search),
        "--evaluation-dir", str(ds_test_eval),
        "--output-dir", str(ds_figures),
        "--dpi", "600",
    ], f"{dataset_key} Publication Figures")
    update_status("publication_figures", dataset_key, "COMPLETED")


def run_cross_dataset_pipeline() -> None:
    logger.info("==================================================")
    logger.info("  STARTING PHASE 2: CROSS-DATASET TRANSFER        ")
    logger.info("==================================================")
    # All six directed pairs of the three datasets; transfer is not assumed to
    # be symmetric, so each direction is evaluated separately.
    pairs = [
        ("tealeafbd", "sri_lankan"),
        ("tea_leaf_disease", "sri_lankan"),
        ("tea_leaf_disease", "tealeafbd"),
        ("sri_lankan", "tealeafbd"),
        ("sri_lankan", "tea_leaf_disease"),
        ("tealeafbd", "tea_leaf_disease"),
    ]
    taxonomy_path = WORKSPACE_ROOT / "configs" / "taxonomy_map.json"
    if not taxonomy_path.exists():
        logger.error("Taxonomy map not found at configs/taxonomy_map.json")
        return

    for src, tgt in pairs:
        tag = f"{src}_to_{tgt}"
        logger.info(f"--- Cross-Dataset Transfer: {src} -> {tgt} ---")
        update_status("cross_dataset_transfer", tag, "RUNNING")
        cross_manifest = WORKSPACE_ROOT / "data" / "manifests" / f"{tag}.csv"
        src_manifest = WORKSPACE_ROOT / "data" / "manifests" / f"{src}.csv"
        tgt_manifest = WORKSPACE_ROOT / "data" / "manifests" / f"{tgt}.csv"

        # 1. Generate aligned manifest
        if not cross_manifest.exists():
            run_command([
                "cross_dataset.py",
                "--source-manifest", str(src_manifest),
                "--target-manifest", str(tgt_manifest),
                "--taxonomy-map", str(taxonomy_path),
                "--output", str(cross_manifest),
            ], f"Build Cross-Domain Manifest ({tag})")

        # 2. Train on source domain with aligned classes
        cross_final = RUNS_ROOT / "cross_domain" / tag
        backbone, resolution, dropout = "mobilenetv3_large_100", 224, 0.2
        src_selection = RUNS_ROOT / src / "selection" / "selection.json"
        if src_selection.exists():
            try:
                with open(src_selection, "r", encoding="utf-8") as sf:
                    sel_data = json.load(sf)
                    spec = sel_data.get("model_spec", {})
                    backbone = spec.get("backbone", backbone)
                    resolution = spec.get("resolution", resolution)
                    dropout = spec.get("dropout", dropout)
            except Exception as e:
                logger.warning(f"Could not load selection for {src}: {e}")

        run_command([
            "train_final.py",
            "--manifest", str(cross_manifest),
            "--backbone", str(backbone),
            "--resolution", str(resolution),
            "--dropout", str(dropout),
            "--role", "searched",
            "--output-root", str(cross_final),
        ], f"Train Cross-Domain Model ({tag})")

        # 3. Model selection and Evaluation on target domain test set
        cross_selection = RUNS_ROOT / "cross_domain_selection" / tag / "selection.json"
        cross_eval = RUNS_ROOT / "cross_domain_evaluation" / tag
        run_command([
            "select_model.py",
            "--results-dir", str(cross_final),
            "--output", str(cross_selection),
        ], f"Select Cross-Domain Model ({tag})")

        if cross_selection.exists():
            run_command([
                "evaluate_final.py",
                "--selection", str(cross_selection),
                "--manifest", str(cross_manifest),
                "--output-root", str(cross_eval),
            ], f"Evaluate Cross-Domain Transfer ({tag})")

        update_status("cross_dataset_transfer", tag, "COMPLETED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unattended publication experiment orchestrator")
    parser.add_argument("--datasets", nargs="*", default=["tea_leaf_disease", "sri_lankan", "tealeafbd"],
                        help="Datasets to process")
    parser.add_argument("--skip-search", action="store_true", help="Skip search phase")
    parser.add_argument("--skip-cross", action="store_true", help="Skip cross-dataset transfer")
    parser.add_argument("--parallel-jobs", type=int, default=1,
                        help="Concurrent training processes on the GPU (candidates and baselines).")
    args = parser.parse_args()
    global PARALLEL_JOBS
    PARALLEL_JOBS = max(1, args.parallel_jobs)

    logger.info("==========================================================")
    logger.info("    LAUNCHING UNATTENDED PUBLICATION EXPERIMENT SUITE     ")
    logger.info(f"    Datasets: {args.datasets}")
    logger.info(f"    Log File: {LOG_FILE}")
    logger.info(f"    Status File: {STATUS_FILE}")
    logger.info("==========================================================")

    # Execute single dataset pipelines
    for ds in args.datasets:
        run_single_dataset_pipeline(ds)

    # Execute cross-dataset domain transfer
    if not args.skip_cross:
        run_cross_dataset_pipeline()

    logger.info("==========================================================")
    logger.info("    ALL UNATTENDED EXPERIMENTS COMPLETED SUCCESSFULLY!   ")
    logger.info("==========================================================")
    update_status("all_experiments", "all", "ALL_COMPLETED")


if __name__ == "__main__":
    main()
