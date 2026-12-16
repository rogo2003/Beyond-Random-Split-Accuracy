# Leakage-controlled evaluation of compact tea leaf disease classifiers

Code and split manifests for the article

> **Beyond Random-Split Accuracy: A Leakage-Controlled Evaluation of Compact Tea Leaf Disease Classifiers Across Datasets, Corruptions, and Mobile Deployment**
> I. H. Hassan, A. T. Ibrahim and V. Ganesalingam, submitted to *Computers and Electronics in Agriculture*, 2026.

The pipeline audits three public tea leaf disease datasets for augmented copies and near-duplicate photographs, splits them so that no duplicate crosses the train/validation/test boundary, searches a space of 176 lightweight configurations, trains and selects one compact model per dataset on validation data alone, and compares it with 7 baselines in-domain, across datasets, on two external test sets, under synthetic corruptions and on two Android phones.

**The full replication package** (all run records, predictions, analysis outputs, trained checkpoints, exported LiteRT models and the article sources, 14 GB) is archived on Zenodo: **[DOI to be added]**. This repository holds the code and the split manifests only.

## Repository layout

| Path | Contents |
|---|---|
| `*.py` | Pipeline: data preparation and duplicate grouping (`data.py`, `duplicate_links.py`), search (`search_runner.py`, `nsga2_search.py`, `search_space.py`), training (`train_final.py`, `baselines.py`), selection and statistics (`select_model.py`, `stats.py`), transfer (`cross_dataset.py`, `external_test.py`), explainability (`xai.py`), export and on-device benchmarking (`export_edge_litert.py`, `benchmark_android.py`) |
| `run_pipeline_unattended.py` | Runs search, training, selection, test evaluation and statistics for one or more datasets |
| `tools/` | Analyses of the locked models (robustness, background shortcut test, sanity checks, transfer-aware and robustness-aware selection, search-algorithm comparison, reference models, latency, duplicate-group-aware statistics `group_aware_stats.py`, baseline tuning sensitivity `baseline_tuning_proxy.py`, `baseline_proxy_extra.py`, `eval_tuned_baselines.py`) and the generators of every table, number and figure of the article (`make_paper_results.py`, `make_figures.py`) |
| `configs/` | Canonical label maps and the verified duplicate link tables |
| `data/` | Split manifests: final (`manifests/`) and initial (`manifests_tau0/`), external test sets, and the Sri Lankan augmentation links |
| `tests/` | Unit tests (`pytest`) |
| `run_*.sh`, `*.bat` | The run scripts used for the article |

## Data

Images are not included. Download the datasets from their original repositories:

| Code | Dataset | Version used | Source |
|---|---|---|---|
| SL | Sri Lankan Tea Leaf Dataset | version 4 | Mendeley Data, doi:10.17632/sjmy6k24d6.4 |
| BD | TeaLeafBD | version 3 | Mendeley Data, doi:10.17632/744vznw5k2.3 |
| TLD | Tea_Leaf_Disease | Kaggle, version 1 | https://www.kaggle.com/datasets/saikatdatta1994/tea-leaf-disease |
| external | Tea sickness dataset (Kenya) | version 2 | Mendeley Data, doi:10.17632/j32xdt2ff5.2 |
| external | TeaLeafDiseaseBD | version 3 | Mendeley Data, doi:10.17632/jcvxm4gh7d.3 |

The manifests identify every image by its relative path and SHA-256 digest. Point them at your copies and verify every image:

```
python tools/relocate_manifests.py --dataset sri_lankan --root "<path to SL root>" --verify-sha256
```

(and likewise for `tealeafbd`, `tea_leaf_disease`, `tea_sickness_kenya` and `tealeafdiseasebd`). Each run must report `0 missing, 0 with a different SHA-256`. Then build the image cache: `python tools/build_image_cache.py`.

## Installation

Python 3.11 with PyTorch 2.11 (CUDA 12.8) was used on Windows 11.

```
pip install -r requirements-lock.txt     # exact versions used for the article
python validate_installation.py
pytest tests
```

`requirements.txt` gives minimum versions. The LiteRT export runs in a separate Linux (WSL) environment, `requirements-litert-wsl.txt`.

## Running

```
# search, training, selection, test evaluation and statistics (several days per dataset on one GPU)
python run_pipeline_unattended.py --datasets tealeafbd --skip-cross --parallel-jobs 3

# analyses of the locked models
bash run_tau8_analysis_bd.sh

# tables, in-text numbers and figures of the article, from the result files
python tools/make_paper_results.py
python tools/make_figures.py
```

To regenerate the article's numbers without retraining, unpack the result archives of the Zenodo package into this folder first. The README of the Zenodo package maps every table and figure of the article to the script and result files that produce it, and lists the steps for each analysis.

Retraining on a GPU is not bit-reproducible, so retrained models will differ slightly from the released checkpoints; every number in the article is computed from the released checkpoints and predictions.

## Notes

- In `configs/duplicate_links.csv`, links whose `reviewer` field reads *first-pass review* are the first-pass verdicts described in the article's declaration on generative AI; links added by the blinded human review name the reviewers. These labels were renamed to that wording on 17 November 2026, after all runs; no link or other field changed. The manifest summaries (`data/manifests/*.summary.json`) therefore give the SHA-256 of the link table before the renaming (`d0c11602e1f8fe51dbe4234582573d66b380ac2def22cdf917f649c8eedf21af`); the released table's own digest is `6bf220dc8b4cade1ef8abd75e4e1f4e32ebf8b2172675ba0663a864003578cfd` (with Windows line endings, as in the Zenodo package).

## Licence

Code: MIT (`LICENSE`). Manifests and duplicate link tables: CC BY 4.0 (`LICENSE-DATA.md`). The images remain under the terms of their original repositories.

## Citation

Please cite the article (see `CITATION.cff`) and the datasets you use.
