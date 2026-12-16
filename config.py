"""Central configuration for the publication-grade tea-leaf pipeline.

The code deliberately separates:
1. immutable dataset preparation;
2. proxy model search using validation data only;
3. full candidate training using train/validation data only;
4. locked test evaluation after a validation-only selection decision;
5. export, parity checks, quantization audit, and device benchmarking.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Tuple


@dataclass(frozen=True)
class DataConfig:
    manifests_dir: Path = Path("data/manifests")
    reports_dir: Path = Path("runs/data_audit")
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    split_seed: int = 42
    # tau* = 8 bits: largest grid value with no cross-label merge and pooled
    # visual precision >= 0.95 (manuscript sec:dup_audit, step 3).
    near_duplicate_hamming: int = 8
    image_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    strict_cross_class_duplicates: bool = False
    require_augmented_parent_link: bool = True
    # Grouping rule (iv): visually verified duplicate links (duplicate_links.py).
    duplicate_links_csv: Path = Path("configs/duplicate_links.csv")
    # Pre-resized copies (tools/build_image_cache.py), keyed by original SHA-256.
    # Off: with parallel loader workers the originals load as fast (~500 img/s),
    # and reading originals keeps the initial and final runs' pre-processing identical.
    use_image_cache: bool = False
    image_cache_dir: Path = Path("data/image_cache/s512")


@dataclass(frozen=True)
class SearchConfig:
    population_size: int = 16
    generations: int = 8
    # Eight seeds (not five): a one-sided Wilcoxon over five paired seeds only
    # reaches p<0.05 if every seed favours NSGA-II (1/2^5 = 0.031), leaving no
    # margin for a single tie/reversal. Eight seeds give the search-vs-random
    # comparison headroom.
    search_seeds: Tuple[int, ...] = (11, 29, 47, 71, 101, 131, 163, 197)
    proxy_epochs: int = 3
    proxy_repeats: int = 3
    proxy_subset_fraction: float = 0.30
    batch_size: int = 32
    num_workers: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-4
    primary_metric: str = "macro_f1"
    objectives: Tuple[str, ...] = ("val_error", "params_m", "flops_m")
    latency_batch: int = 1
    latency_warmup_runs: int = 10
    latency_measure_runs: int = 50
    checkpoint_dir: Path = Path("runs/search")
    # Fixed bounds make normalized hypervolume comparable across algorithms/runs.
    objective_bounds: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "val_error": (0.0, 1.0),
        "params_m": (0.0, 8.0),
        "flops_m": (0.0, 1200.0),
        "latency_ms": (0.0, 250.0),
    })


@dataclass(frozen=True)
class FinalTrainConfig:
    epochs: int = 60
    batch_size: int = 32
    # Decoding in the main process left the GPU idle; seeded workers keep runs
    # reproducible for a fixed worker count. 2 per process: with --parallel-jobs 3,
    # 6 workers per shard (each loading the CUDA libraries, ~2.5 GB of commit) exhausted
    # Windows virtual memory (WinError 1455) and froze the shards on 4 Oct 2026.
    num_workers: int = 2
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    early_stop_patience: int = 10
    mixed_precision: bool = True
    class_weighted_loss: bool = True
    seeds: Tuple[int, ...] = (0, 1, 2, 3, 4)
    checkpoint_dir: Path = Path("runs/final")
    selection_dir: Path = Path("runs/selection")
    evaluation_dir: Path = Path("runs/test_evaluation")
    n_bootstrap: int = 5000
    ece_bins: int = 15
    primary_metric: str = "macro_f1"
    # Predeclared default deployment constraints. Change before test evaluation.
    max_model_size_mb: float = 5.0
    max_params_m: float = 3.0
    max_flops_m: float = 400.0


@dataclass(frozen=True)
class ExportConfig:
    output_dir: Path = Path("runs/export")
    target_formats: Tuple[str, ...] = ("onnx", "tflite")
    quantize: str = "int8"
    calibration_images: int = 256
    parity_images: int = 64
    parity_atol: float = 1e-3
    parity_rtol: float = 1e-2
    require_integer_ops: bool = False
    edge_results_csv: Path = Path("runs/export/edge_benchmark.csv")


@dataclass(frozen=True)
class XAIConfig:
    samples_per_class: int = 20
    deletion_steps: int = 20
    insertion_steps: int = 20
    occlusion_patch: int = 24
    randomization_layers: int = 3
    output_dir: Path = Path("runs/xai")


DATA = DataConfig()
SEARCH = SearchConfig()
FINAL = FinalTrainConfig()
EXPORT = ExportConfig()
XAI = XAIConfig()

ALL_OBJECTIVES = ("val_error", "params_m", "flops_m", "latency_ms")
OBJECTIVE_NAMES = tuple(SEARCH.objectives)


def snapshot() -> dict:
    """JSON-serializable configuration snapshot saved with every run."""
    return {
        "data": asdict(DATA),
        "search": asdict(SEARCH),
        "final": asdict(FINAL),
        "export": asdict(EXPORT),
        "xai": asdict(XAI),
    }
