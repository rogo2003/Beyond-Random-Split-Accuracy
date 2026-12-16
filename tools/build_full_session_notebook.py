"""Build the sanitized Kaggle single-session notebook."""
from pathlib import Path
import json

def code(source: str):
    return {
        "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
        "source": (source.strip() + "\n").splitlines(keepends=True),
    }


def markdown(source: str):
    return {
        "cell_type": "markdown", "metadata": {},
        "source": (source.strip() + "\n").splitlines(keepends=True),
    }


nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}}
nb["cells"] = [
    markdown("""
# TeaLeafBD full single-dataset paper analysis

This notebook runs dataset preparation, search comparison, aggregation, candidate training,
baselines, locked-test evaluation, statistics, XAI, edge export, parity checks, and figures in
one ordered workflow. It uses the complete predeclared manuscript protocol. Long training stages
skip completed model artifacts, allowing the same notebook to resume from a Kaggle output dataset.

Enable a GPU accelerator before running all cells. Every subprocess is checked, so a failed
stage stops the notebook instead of producing misleading downstream errors.
"""),
    code("""
from pathlib import Path
import json, os, re, shutil, subprocess, sys, time

DATASET_KEY = "tealeafbd"
CODE_INPUT = Path("/kaggle/input/datasets/rogo1985/tea-leaf-codes/tea_leaf_publication_pipeline_v3")
DATA_INPUT = Path("/kaggle/input/datasets/bmshahriaalam/tealeafbd-tea-leaf-disease-detection")
WORK = Path("/kaggle/working/tea_leaf_publication_pipeline_v3")
RAM_DATA = Path("/tmp/tealeafbd")
RUNS = Path("runs/tealeafbd/session")
MANIFEST = Path("data/manifests/tealeafbd.csv")

# Full single-dataset paper protocol.
SEARCH_SEEDS = (11, 29, 47, 71, 101)
POP_SIZE = 16
GENERATIONS = 8
PROXY_EPOCHS = 3
PROXY_REPEATS = 3
PROXY_SUBSET = 0.30
FINAL_EPOCHS = 60
FINAL_SEEDS = [0, 1, 2, 3, 4]
N_CANDIDATES = 24
XAI_SAMPLES_PER_CLASS = 20
N_BOOTSTRAP = 5000

def run(*args):
    command = [str(arg) for arg in args]
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, check=True)

print("GPU:", subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    text=True, capture_output=True
).stdout.strip() or "NOT DETECTED")
"""),
    markdown("## Setup"),
    code("""
if not CODE_INPUT.is_dir():
    raise FileNotFoundError(f"Code dataset not found: {CODE_INPUT}")
if not DATA_INPUT.is_dir():
    raise FileNotFoundError(f"TeaLeafBD dataset not found: {DATA_INPUT}")

shutil.copytree(CODE_INPUT, WORK, dirs_exist_ok=True)
os.chdir(WORK)
print("Working directory:", Path.cwd())

# Sanitize legacy code-dataset copies that accidentally embedded a pip CLI fragment.
requirements = Path("requirements.txt")
requirement_lines = requirements.read_text(encoding="utf-8").splitlines()
requirement_lines = [line for line in requirement_lines if not line.strip().startswith("upgrade ")]
requirements.write_text("\\n".join(requirement_lines) + "\\n", encoding="utf-8")

run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt")
run(sys.executable, "validate_installation.py")
"""),
    code("""
config_path = Path("config.py")
text = config_path.read_text(encoding="utf-8")
settings = {
    "near_duplicate_hamming": "0",
    "search_seeds": repr(SEARCH_SEEDS),
    "proxy_epochs": str(PROXY_EPOCHS),
    "proxy_repeats": str(PROXY_REPEATS),
    "proxy_subset_fraction": str(PROXY_SUBSET),
    "epochs": str(FINAL_EPOCHS),
    "n_bootstrap": str(N_BOOTSTRAP),
}
for name, value in settings.items():
    pattern = rf"(?m)^(\\s*{name}\\s*:[^=]+?=\\s*).*$"
    text, count = re.subn(pattern, rf"\\g<1>{value}", text, count=1)
    if count != 1:
        raise RuntimeError(f"Could not set {name} in config.py")
config_path.write_text(text, encoding="utf-8")

run(sys.executable, "-c", (
    "from config import DATA, SEARCH, FINAL; "
    "print('duplicate threshold:', DATA.near_duplicate_hamming); "
    "print('search:', SEARCH.search_seeds, SEARCH.proxy_epochs, "
    "SEARCH.proxy_repeats, SEARCH.proxy_subset_fraction); "
    "print('final:', FINAL.epochs, FINAL.n_bootstrap)"
))
"""),
    markdown("## Dataset manifest"),
    code("""
if not RAM_DATA.exists():
    started = time.time()
    shutil.copytree(DATA_INPUT, RAM_DATA)
    print(f"Dataset cached in {time.time() - started:.1f}s")
else:
    print("Using existing RAM cache:", RAM_DATA)

run(sys.executable, "data.py", "prepare",
    "--dataset-key", DATASET_KEY, "--root", RAM_DATA, "--output", MANIFEST)
run(sys.executable, "data.py", "verify", "--manifest", MANIFEST)
run(sys.executable, "audit_datasets.py", "--manifests", MANIFEST,
    "--output", RUNS / "data_audit.json")

summary = json.loads(MANIFEST.with_suffix(".summary.json").read_text())
print(json.dumps({k: summary[k] for k in (
    "n_discovered", "n_included", "n_invalid", "n_independent_groups", "split_counts"
)}, indent=2))
"""),
    markdown("## Search and aggregation"),
    code("""
search_root = RUNS / "search"
run(sys.executable, "search_runner.py", "--manifest", MANIFEST,
    "--algorithm", "compare", "--pop-size", POP_SIZE,
    "--generations", GENERATIONS, "--output", search_root)
run(sys.executable, "aggregate_search.py", "--search-root", search_root,
    "--output", search_root / "aggregate")
"""),
    markdown("## Proxy fidelity, Pareto candidates, and baselines"),
    code("""
import pandas as pd

history = search_root / "aggregate/nsga2_all_runs_history.csv"
history_frame = pd.read_csv(history)
n_candidates = min(N_CANDIDATES, history_frame["genotype_id"].nunique())
candidate_csv = RUNS / "proxy_validation/candidates.csv"
run(sys.executable, "proxy_validation.py", "--search-history", history,
    "--output", candidate_csv, "--n-candidates", n_candidates)

candidates = pd.read_csv(candidate_csv)
display(candidates)
run(sys.executable, "run_candidates.py", "--manifest", MANIFEST,
    "--candidates", candidate_csv, "--role", "proxy_validation",
    "--seeds", *FINAL_SEEDS, "--output-root", RUNS / "final")

pareto_csv = search_root / "aggregate/nsga2_consolidated_pareto.csv"
run(sys.executable, "run_candidates.py", "--manifest", MANIFEST,
    "--candidates", pareto_csv, "--role", "searched",
    "--seeds", *FINAL_SEEDS, "--output-root", RUNS / "final")
"""),
    code("""
# All seven declared baselines under the identical five-seed training protocol.
run(sys.executable, "baselines.py", "--manifest", MANIFEST,
    "--seeds", *FINAL_SEEDS, "--output-root", RUNS / "final")
"""),
    markdown("## Frozen selection and locked-test evaluation"),
    code("""
selection_path = RUNS / "selection/selection.json"
run(sys.executable, "select_model.py", "--results-dir", RUNS / "final",
    "--candidate-csv", pareto_csv, "--output", selection_path)

selection = json.loads(selection_path.read_text())
print("Selected:", selection["selected_model_id"], "seed", selection["selected_seed"])

run(sys.executable, "evaluate_final.py", "--selection", selection_path,
    "--manifest", MANIFEST, "--output-root", RUNS / "test_evaluation",
    "--n-bootstrap", N_BOOTSTRAP)
run(sys.executable, "evaluate_baselines.py", "--selection", selection_path,
    "--manifest", MANIFEST, "--final-dir", RUNS / "final",
    "--output-root", RUNS / "test_evaluation", "--n-bootstrap", N_BOOTSTRAP)
run(sys.executable, "stats.py", "--evaluation-dir", RUNS / "test_evaluation",
    "--final-dir", RUNS / "final", "--output-dir", RUNS / "statistics",
    "--reference-model", selection["selected_model_id"],
    "--search-history", history, "--proxy-candidates", candidate_csv)
"""),
    markdown("## XAI, edge export, parity, and figures"),
    code("""
run(sys.executable, "xai.py", "--selection", selection_path,
    "--manifest", MANIFEST, "--output-dir", RUNS / "xai",
    "--samples-per-class", XAI_SAMPLES_PER_CLASS)

checkpoint = Path(selection["selected_checkpoint"])
for quantization in ("none", "fp16", "int8"):
    run(sys.executable, "export_edge.py", "--checkpoint", checkpoint,
        "--manifest", MANIFEST, "--quantize", quantization,
        "--output-dir", RUNS / "export")

export_dir = RUNS / "export" / selection["selected_model_id"] / f"seed_{selection['selected_seed']}" / "int8"
run(sys.executable, "conversion_parity.py", "--checkpoint", checkpoint,
    "--manifest", MANIFEST, "--onnx", export_dir / "model.onnx",
    "--saved-model", export_dir / "saved_model",
    "--tflite", export_dir / "model_int8.tflite",
    "--output", RUNS / "export/conversion_parity.json")
run(sys.executable, "evaluate_tflite.py", "--tflite", export_dir / "model_int8.tflite",
    "--manifest", MANIFEST, "--checkpoint", checkpoint,
    "--output", RUNS / "export/tflite_test_metrics.json")

run(sys.executable, "generate_publication_figures.py", "--search-dir", search_root,
    "--evaluation-dir", RUNS / "test_evaluation",
    "--output-dir", RUNS / "figures", "--dpi", 600)
"""),
    markdown("## Package artifacts"),
    code("""
archive = shutil.make_archive(
    "/kaggle/working/tealeafbd_single_session_results", "zip", RUNS
)
print("Results archive:", archive)
print("Size (MB):", round(Path(archive).stat().st_size / 1024**2, 2))
"""),
]

output = Path("tea-leaf-paper-full-analysis.ipynb")
output.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(output)
