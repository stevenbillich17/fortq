from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


@dataclass
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    auprc: float
    threshold: float
    ece: float = 0.0
    brier: float = 0.0


def expected_calibration_error(
    labels: list[int],
    probs:  list[float],
    n_bins: int = 15,
) -> float:
    """
    Expected Calibration Error with `n_bins` equal-width confidence bins.

    ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|

    where for binary tasks `conf` is max(p, 1-p) (the model's confidence in its
    own prediction) and `acc` is whether that prediction matches the label.
    """
    y_true  = np.array(labels)
    y_score = np.array(probs)
    if len(y_true) == 0:
        return 0.0

    y_pred       = (y_score >= 0.5).astype(int)
    confidences  = np.where(y_pred == 1, y_score, 1.0 - y_score)
    correctness  = (y_pred == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece  = 0.0
    n    = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        # last bin includes 1.0
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_acc  = correctness[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def brier_score(labels: list[int], probs: list[float]) -> float:
    """Mean squared error between predicted probability and true label."""
    y_true  = np.array(labels, dtype=float)
    y_score = np.array(probs,  dtype=float)
    if len(y_true) == 0:
        return 0.0
    return float(np.mean((y_score - y_true) ** 2))


def compute_metrics(
    labels: list[int],
    probs: list[float],
    threshold: float | None = None,
    beta: float = 1.0,
) -> Metrics:
    """
    Compute classification metrics with an automatically selected threshold.

    Parameters
    ----------
    labels:    ground-truth binary labels
    probs:     predicted positive-class probabilities
    threshold: if given, use this fixed cut-off; otherwise auto-select
    beta:      F-beta exponent used for threshold search
               beta=1.0  → standard F1  (balanced precision / recall)
               beta=0.5  → F0.5         (precision weighted 2x over recall)
               beta=2.0  → F2           (recall weighted 2x over precision)
    """
    y_true  = np.array(labels)
    y_score = np.array(probs)

    if y_true.sum() == 0:
        return Metrics(
            accuracy=float((y_score < 0.5).mean()),
            precision=0.0, recall=0.0, f1=0.0, auprc=0.0, threshold=0.5,
        )

    if threshold is None:
        prec, rec, thresholds = precision_recall_curve(y_true, y_score)
        # Drop the last point (no corresponding threshold).
        p, r = prec[:-1], rec[:-1]
        b2    = beta ** 2
        denom = b2 * p + r
        fbeta = np.where(
            denom > 0,
            (1.0 + b2) * p * r / np.where(denom > 0, denom, 1.0),
            0.0,
        )
        threshold = float(thresholds[int(np.argmax(fbeta))])

    y_pred = (y_score >= threshold).astype(int)

    return Metrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        auprc=float(average_precision_score(y_true, y_score)),
        threshold=float(threshold),
        ece=expected_calibration_error(labels, probs),
        brier=brier_score(labels, probs),
    )
