
from __future__ import annotations

import csv
import datetime as dt
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parents[1]                  # cloud_service/
REPO = CLOUD.parent                      # original repo root (for caches)
sys.path.insert(0, str(CLOUD))

RESULTS = HERE / "results"
CKPTS = HERE / "checkpoints"
SPLITS = CLOUD / "data_splits"
DEFAULT_CACHE = REPO / "experiment_multiple_models" / "cache"

ENCODERS_D = {
    "gte_small_onnx": 384,
    "bge_small_en_v15_onnx": 384,
    "e5_small_v2_onnx": 384,
    "all_minilm_l6_v2": 384,
    "distilbert": 768,
    "tinybert": 312,
}
TOP3 = ["gte_small_onnx", "bge_small_en_v15_onnx", "e5_small_v2_onnx"]

BOOT = 2000
PERM = 2000


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p))


def paired_bootstrap_gap(y, Pq, Pc, rng) -> tuple[float, float, float]:
    n = len(y)
    diffs = []
    for _ in range(BOOT):
        b = rng.integers(0, n, n)
        if y[b].sum() == 0:
            continue
        mq = float(np.mean([auprc(y[b], p[b]) for p in Pq]))
        mc = float(np.mean([auprc(y[b], p[b]) for p in Pc]))
        diffs.append(mq - mc)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def paired_row_permutation(y, Pq, Pc, rng) -> tuple[float, float]:
    n = len(y)
    n_obs = len(Pq)
    mq0 = float(np.mean([auprc(y, p) for p in Pq]))
    mc0 = float(np.mean([auprc(y, p) for p in Pc]))
    observed = mq0 - mc0
    Pq_arr, Pc_arr = np.stack(Pq), np.stack(Pc)
    null_abs = []
    for _ in range(PERM):
        swap = rng.integers(0, 2, n).astype(bool)
        Pq_p = np.where(swap[None, :], Pc_arr, Pq_arr)
        Pc_p = np.where(swap[None, :], Pq_arr, Pc_arr)
        mq = float(np.mean([auprc(y, Pq_p[s]) for s in range(n_obs)]))
        mc = float(np.mean([auprc(y, Pc_p[s]) for s in range(n_obs)]))
        null_abs.append(abs(mq - mc))
    p_val = (np.sum(np.array(null_abs) >= abs(observed)) + 1) / (PERM + 1)
    return observed, float(p_val)


def cohens_dz(diffs: list[float]) -> float:
    d = np.asarray(diffs, dtype=float)
    if d.size < 2:
        return float("nan")
    sd = float(d.std(ddof=1))
    if sd == 0:
        return float("inf") if d.mean() != 0 else 0.0
    return float(d.mean() / sd)


def holm_step_down(p_values: list[float], alpha: float = 0.05):
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    rank, passes = [0] * m, [False] * m
    failed = False
    for k, idx in enumerate(order, start=1):
        rank[idx] = k
        if not failed and p_values[idx] <= alpha / (m - k + 1):
            passes[idx] = True
        else:
            failed = True
    return rank, passes


def matched_control_row(encoder, split, y, Pq, Pc, rng) -> dict:
    """Full triangulation row for one (encoder, split) cell."""
    per_obs = [auprc(y, Pq[i]) - auprc(y, Pc[i]) for i in range(len(Pq))]
    mean_q = float(np.mean([auprc(y, p) for p in Pq]))
    mean_c = float(np.mean([auprc(y, p) for p in Pc]))
    d_obs, lo, hi = paired_bootstrap_gap(y, Pq, Pc, rng)
    _, perm_p = paired_row_permutation(y, Pq, Pc, rng)
    return {
        "encoder": encoder, "split": split, "n_obs": len(Pq),
        "mean_q": round(mean_q, 6), "mean_c": round(mean_c, 6),
        "delta_auprc": round(d_obs, 6),
        "boot_ci_lo": round(lo, 6), "boot_ci_hi": round(hi, 6),
        "perm_p_two_sided": round(perm_p, 6),
        "cohens_dz": round(cohens_dz(per_obs), 4),
        "timestamp": now(),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  -> {path}  ({len(rows)} rows)")


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
