"""Deterministic repeated proxy evaluation for configuration search."""
from __future__ import annotations

import gc
import hashlib
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import SEARCH
from data import load_train_val, make_loader_generator, seed_worker, subset_by_fraction, unpack_batch
from metrics import classification_metrics
from model_factory import build_model, count_flops_millions, count_params_millions
from search_space import Genotype

_PENALTY = {"val_error": 1.0, "params_m": 1e6, "flops_m": 1e9, "latency_ms": 1e6}

_unpenalized_objectives = set(SEARCH.objectives) - set(_PENALTY)
if _unpenalized_objectives:
    raise ValueError(
        f"SEARCH.objectives includes {sorted(_unpenalized_objectives)}, which have no "
        f"entry in objectives._PENALTY ({sorted(_PENALTY)}). A failed genotype evaluation "
        "penalizes every active objective; add a penalty value for each new objective "
        "before running search, or this would otherwise raise a KeyError from inside the "
        "exception handler on the first genotype failure, crashing the whole search run "
        "and losing all accumulated history."
    )


def stable_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:8], 16)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def measure_latency_ms(model: nn.Module, resolution: int, device: torch.device) -> float:
    model.eval().to(device)
    dummy = torch.randn(SEARCH.latency_batch, 3, resolution, resolution, device=device)
    times = []
    with torch.inference_mode():
        for i in range(SEARCH.latency_warmup_runs + SEARCH.latency_measure_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter_ns()
            model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= SEARCH.latency_warmup_runs:
                times.append((time.perf_counter_ns() - start) / 1e6)
    return float(np.median(times))


def _proxy_once(genotype: Genotype, train_ds, val_loader: DataLoader, num_classes: int, seed: int, device: torch.device) -> float:
    # Datasets/val_loader are built once per genotype and reused across
    # repeats; only the class-stratified subset, model init, and train loader
    # order vary with `seed`.
    set_seed(seed)
    proxy_train = subset_by_fraction(train_ds, SEARCH.proxy_subset_fraction, seed)
    model = build_model(genotype, num_classes=num_classes, pretrained=True).to(device)
    generator = make_loader_generator(seed)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    train_loader = DataLoader(
        proxy_train, batch_size=SEARCH.batch_size, shuffle=True,
        num_workers=SEARCH.num_workers, drop_last=False,
        worker_init_fn=seed_worker, generator=generator,
        pin_memory=use_amp, persistent_workers=SEARCH.num_workers > 0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=SEARCH.lr, weight_decay=SEARCH.weight_decay)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(SEARCH.proxy_epochs):
        for batch in train_loader:
            x, y, _ = unpack_batch(batch)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
    # Persistent workers keep Windows shared-memory file-mapping handles alive
    # until this loader is actually collected; every repeat/genotype builds a
    # fresh one, so force prompt teardown instead of waiting on cyclic GC,
    # which otherwise lets handles from several loaders pile up at once and
    # exhaust the paging-file commit limit mid-search.
    del train_loader
    gc.collect()
    outputs, labels = [], []
    model.eval()
    with torch.inference_mode():
        for batch in val_loader:
            x, y, _ = unpack_batch(batch)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x.to(device))
            outputs.append(out.cpu().numpy())
            labels.append(y.numpy())
    metrics = classification_metrics(np.concatenate(labels), np.concatenate(outputs))
    return float(metrics[SEARCH.primary_metric])


def evaluate_genotype(genotype: Genotype, manifest: Path, search_seed: int) -> Dict:
    active = set(SEARCH.objectives)
    device = resolve_device()
    result = genotype.to_dict() | {"genotype_id": genotype.genotype_id(), "search_seed": int(search_seed)}
    try:
        # Build the train/val datasets (and read the class count) once per
        # genotype; reused across all proxy repeats to avoid reloading and
        # re-verifying the immutable manifest on every repeat.
        train_ds, val_ds, class_to_idx = load_train_val(manifest, genotype.resolution)
        num_classes = len(class_to_idx)
        set_seed(stable_seed(genotype.genotype_id(), "profile"))
        profile_model = build_model(genotype, num_classes=num_classes, pretrained=False)
        if "params_m" in active:
            result["params_m"] = count_params_millions(profile_model)
        if "flops_m" in active:
            result["flops_m"] = count_flops_millions(profile_model, genotype.resolution)
        if "latency_ms" in active:
            result["latency_ms"] = measure_latency_ms(profile_model, genotype.resolution, device)
        # Release the profiling model (possibly resident on `device`, e.g. after
        # latency measurement) before the training phase below builds a second,
        # separate model -- otherwise both are held in memory simultaneously.
        del profile_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if "val_error" in active:
            use_amp = device.type == "cuda"
            val_loader = DataLoader(
                val_ds, batch_size=SEARCH.batch_size, shuffle=False,
                num_workers=SEARCH.num_workers, pin_memory=use_amp,
                persistent_workers=SEARCH.num_workers > 0,
            )
            scores = []
            for repeat in range(SEARCH.proxy_repeats):
                seed = stable_seed(genotype.genotype_id(), search_seed, repeat)
                scores.append(_proxy_once(genotype, train_ds, val_loader, num_classes, seed, device))
            del val_loader
            gc.collect()
            result["proxy_macro_f1_repeats"] = scores
            result["proxy_macro_f1_median"] = float(np.median(scores))
            result["proxy_macro_f1_std"] = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
            result["val_error"] = 1.0 - result["proxy_macro_f1_median"]
        result["build_failed"] = False
    except Exception as exc:
        for name in SEARCH.objectives:
            result[name] = _PENALTY[name]
        result["build_failed"] = True
        result["error"] = f"{exc.__class__.__name__}: {exc}"
    return result
