
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parents[1]                          # cloud_service/
STRONGER = CLOUD / "experiment_stronger_old"
sys.path.insert(0, str(CLOUD))

_spec = importlib.util.spec_from_file_location("stronger_common", STRONGER / "common.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

STAT_SEED = 20260623
_N = 15
_SIGNS = ((np.arange(2 ** _N)[:, None] >> np.arange(_N)) & 1).astype(np.int8) * 2 - 1


def exact_sign_perm_p(diffs: np.ndarray) -> float:
    """Two-sided exact paired sign-flip permutation p (all 2^n flips when n=15)."""
    d = np.asarray(diffs, dtype=float)
    if len(d) == _N:
        signs = _SIGNS
    else:
        rng = np.random.default_rng(STAT_SEED)
        signs = rng.integers(0, 2, (20000, len(d))) * 2 - 1
    obs = abs(d.mean())
    return float(np.mean(np.abs(signs @ d) / len(d) >= obs - 1e-12))


def boot_ci(diffs: np.ndarray, rng, b: int = 2000) -> tuple[float, float]:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    means = np.array([d[rng.integers(0, n, n)].mean() for _ in range(b)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_cell(split, dq, dc, rng, **extra) -> dict:
    """One fold-level paired matched-control row from per-run AUPRCs dq, dc (len 15).
    dq = treatment arm (circuit / entangled), dc = control (matched / product)."""
    diffs = np.asarray(dq) - np.asarray(dc)
    delta = float(diffs.mean())
    lo, hi = boot_ci(diffs, rng)
    perm_p = exact_sign_perm_p(diffs)
    dz = C.cohens_dz(list(diffs))
    p_tost, mde = C.tost_paired(diffs)
    finite = p_tost == p_tost
    row = {
        "split": split, "n_obs": len(diffs),
        "mean_q": round(float(np.mean(dq)), 6), "mean_c": round(float(np.mean(dc)), 6),
        "delta_auprc": round(delta, 6),
        "boot_ci_lo": round(lo, 6), "boot_ci_hi": round(hi, 6),
        "perm_p_two_sided": round(perm_p, 6),
        "cohens_dz": round(dz, 4),
        "p_tost": round(p_tost, 6) if finite else "",
        "equivalence": ("EQUIVALENT" if (finite and p_tost < 0.05) else "not shown"),
        "mde_80pct_power": round(mde, 6) if mde == mde else "",
        "method": "fold-level paired AUPRC (n=15), exact sign-flip perm",
        "timestamp": C.now(),
    }
    row.update(extra)
    return row
