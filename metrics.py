"""Classification, calibration, and paired-comparison metrics."""
from __future__ import annotations

import numpy as np
from scipy.special import softmax
from scipy.stats import binomtest
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    recall_score,
)


# Metrics from classification_metrics() where a *lower* value is better.
# Everything else (accuracy, balanced_accuracy, macro_f1) is higher-is-better.
LOWER_IS_BETTER_METRICS = frozenset({"nll", "brier", "ece"})


def worst_metric_value(metric_name: str) -> float:
    """Initial 'no checkpoint yet' sentinel for the given metric's direction."""
    return float("inf") if metric_name in LOWER_IS_BETTER_METRICS else float("-inf")


def metric_improved(candidate: float, best: float, metric_name: str, min_delta: float = 1e-12) -> bool:
    """True if `candidate` is a real improvement over `best` for this metric's direction."""
    if metric_name in LOWER_IS_BETTER_METRICS:
        return candidate < best - min_delta
    return candidate > best + min_delta


def ensure_probabilities(output: np.ndarray) -> np.ndarray:
    output = np.asarray(output, dtype=np.float64)
    if output.ndim != 2:
        raise ValueError(f"Expected (N,C) output, received {output.shape}")
    if not np.all(np.isfinite(output)):
        raise ValueError(
            "Model output contains non-finite values (NaN/Inf); refusing to silently "
            "produce an all-NaN probability row that argmax would read as class 0"
        )
    is_probability = (
        np.all(output >= -1e-7)
        and np.all(output <= 1.0 + 1e-7)
        and np.allclose(output.sum(axis=1), 1.0, atol=1e-4, rtol=1e-4)
    )
    probs = np.clip(output, 0.0, 1.0) if is_probability else softmax(output, axis=1)
    probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return probs


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15, already_normalized: bool = False):
    if not already_normalized:
        probs = ensure_probabilities(probs)
    labels = np.asarray(labels, dtype=int)
    confidence = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    correct = (predicted == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, reliability = 0.0, []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (confidence >= lo) & (confidence <= hi) if i == 0 else (confidence > lo) & (confidence <= hi)
        count = int(mask.sum())
        accuracy = float(correct[mask].mean()) if count else float("nan")
        mean_confidence = float(confidence[mask].mean()) if count else float("nan")
        if count:
            ece += count / len(labels) * abs(accuracy - mean_confidence)
        reliability.append({
            "bin_lower": float(lo), "bin_upper": float(hi), "count": count,
            "accuracy": accuracy, "confidence": mean_confidence,
        })
    return float(ece), reliability


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray, already_normalized: bool = False) -> float:
    if not already_normalized:
        probs = ensure_probabilities(probs)
    n_classes = probs.shape[1]
    y_true = np.asarray(y_true, dtype=int)
    if y_true.size and (y_true.min() < 0 or y_true.max() >= n_classes):
        # np.eye(n_classes)[y_true] would otherwise silently wrap a negative
        # label to the last class via numpy's negative-index semantics.
        raise ValueError(f"y_true contains label(s) outside the valid range [0, {n_classes - 1}]")
    one_hot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def classification_metrics(y_true: np.ndarray, model_output: np.ndarray, class_names=None, ece_bins: int = 15) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probs = ensure_probabilities(model_output)
    y_pred = probs.argmax(axis=1)
    n_classes = probs.shape[1]
    labels = np.arange(n_classes)
    if class_names is None:
        class_names = [str(i) for i in labels]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    ece, reliability = expected_calibration_error(probs, y_true, ece_bins, already_normalized=True)
    return {
        "accuracy": float(np.mean(y_pred == y_true)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "nll": float(log_loss(y_true, probs, labels=labels)),
        "brier": multiclass_brier_score(y_true, probs, already_normalized=True),
        "ece": ece,
        "per_class": {
            str(class_names[i]): {
                "precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i]),
            } for i in labels
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "reliability": reliability,
        "n_samples": int(len(y_true)),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    a_correct = np.asarray(pred_a, dtype=int) == y_true
    b_correct = np.asarray(pred_b, dtype=int) == y_true
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)
    return {"a_correct_b_wrong": b, "a_wrong_b_correct": c, "discordant": b + c, "p_value": p}


def stuart_maxwell_test(pred_a: np.ndarray, pred_b: np.ndarray, n_classes: int) -> dict:
    """Stuart-Maxwell test for marginal homogeneity across K predictions."""
    from scipy.stats import chi2

    if n_classes < 2:
        raise ValueError(f"stuart_maxwell_test requires at least 2 classes, got n_classes={n_classes}")

    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    labels = np.arange(n_classes)
    cm = confusion_matrix(pred_a, pred_b, labels=labels)
    
    # Calculate marginal differences d_i = row_i - col_i for first K-1 classes
    k = n_classes
    if k <= 2:
        # For 2 classes, Stuart-Maxwell reduces to McNemar
        b, c = cm[0, 1], cm[1, 0]
        stat = ((abs(b - c) - 1.0) ** 2) / max(1, b + c) if (b + c) > 0 else 0.0
        p_val = float(chi2.sf(stat, df=1))
        return {"statistic": float(stat), "df": 1, "p_value": p_val, "contingency_matrix": cm.tolist()}

    row_sum = cm.sum(axis=1)[: k - 1]
    col_sum = cm.sum(axis=0)[: k - 1]
    d = row_sum - col_sum

    # Build (K-1) x (K-1) covariance matrix V
    V = np.zeros((k - 1, k - 1), dtype=float)
    for i in range(k - 1):
        for j in range(k - 1):
            if i == j:
                V[i, i] = row_sum[i] + col_sum[i] - 2 * cm[i, i]
            else:
                V[i, j] = -(cm[i, j] + cm[j, i])

    # np.linalg.pinv computes a Moore-Penrose pseudo-inverse and does not
    # raise on a singular V; a genuine failure here (e.g. NaN from a
    # pathological confusion matrix) should propagate rather than be
    # reported as a fabricated "not significant" result.
    inv_V = np.linalg.pinv(V)
    stat = float(d.T @ inv_V @ d)
    df = k - 1
    p_val = float(chi2.sf(stat, df=df))

    return {"statistic": stat, "df": df, "p_value": p_val, "contingency_matrix": cm.tolist()}

