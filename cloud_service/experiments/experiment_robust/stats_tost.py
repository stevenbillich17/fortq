from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from common import RESULTS, REPO, write_csv, now

DELTA = 0.005
ALPHA = 0.05
POWER_TARGET = 0.80

OLD_KFOLD = REPO / "experiment_multiple_models" / "results" / "kfold_cv_results.csv"
NEW_T2 = RESULTS / "claqs4_kfold.csv"


def tost_paired(diffs: np.ndarray, delta: float = DELTA) -> tuple[float, float, float]:
    """Returns (p_lower, p_upper, p_tost). Equivalence if p_tost < alpha."""
    n = len(diffs)
    if n < 3:
        return float("nan"), float("nan"), float("nan")
    m, se = diffs.mean(), diffs.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0, 0.0, 0.0
    t_low = (m + delta) / se     # H0: mean <= -delta
    t_up = (m - delta) / se      # H0: mean >= +delta
    p_low = 1 - stats.t.cdf(t_low, df=n - 1)
    p_up = stats.t.cdf(t_up, df=n - 1)
    return float(p_low), float(p_up), float(max(p_low, p_up))


def mde(diffs: np.ndarray, power: float = POWER_TARGET, alpha: float = ALPHA) -> float:
    """Minimum detectable paired-mean effect at the given power."""
    n = len(diffs)
    if n < 3:
        return float("nan")
    sd = diffs.std(ddof=1)
    t_alpha = stats.t.ppf(1 - alpha / 2, df=n - 1)
    t_beta = stats.t.ppf(power, df=n - 1)
    return float((t_alpha + t_beta) * sd / np.sqrt(n))


def gaps_from_kfold_csv(path: Path, quantum: str, control: str,
                        model_col: str = "model", split_val: str = "test_pm",
                        protocol: str | None = None,
                        ) -> dict[str, np.ndarray]:
    """Per-encoder arrays of per-(seed, fold) AUPRC gaps quantum - control."""
    cells: dict = defaultdict(dict)
    with path.open() as fh:
        for r in csv.DictReader(fh):
            split = r.get("split", "")
            if split != split_val:
                continue
            if protocol is not None and r.get("protocol", protocol) != protocol:
                continue
            key = (r["encoder"], r["seed"], r["fold"])
            cells[key][r[model_col]] = float(r["auprc"])
    out: dict[str, list] = defaultdict(list)
    for (enc, _s, _f), d in sorted(cells.items()):
        if quantum in d and control in d:
            out[enc].append(d[quantum] - d[control])
    return {k: np.array(v) for k, v in out.items()}


def main() -> None:
    rows = []

    sources = []
    if OLD_KFOLD.exists():
        sources.append(("kfold_2026-06-01", OLD_KFOLD,
                        [("vqc-claqs", "vqc-claqs-classical"),
                         ("qnn", "vqc-claqs-classical"),
                         ("vqc-amp", "vqc-claqs-classical"),
                         ("vqc", "vqc-claqs-classical")]))
    if NEW_T2.exists():
        sources.append(("claqs4_T2", NEW_T2,
                        [("vqc-claqs", "vqc-claqs-classical")], "kfold"))
        sources.append(("claqs4_T8_nested", NEW_T2,
                        [("vqc-claqs", "vqc-claqs-classical")], "nested"))

    for entry in sources:
        study, path, pairs = entry[0], entry[1], entry[2]
        proto = entry[3] if len(entry) > 3 else None
        for quantum, control in pairs:
            gaps = gaps_from_kfold_csv(path, quantum, control, protocol=proto)
            for enc, d in gaps.items():
                p_low, p_up, p_tost = tost_paired(d)
                eq = "EQUIVALENT" if p_tost < ALPHA else "not shown"
                m = mde(d)
                rows.append(dict(
                    study=study, encoder=enc, quantum=quantum, control=control,
                    n_obs=len(d), mean_gap=round(float(d.mean()), 6),
                    sd_gap=round(float(d.std(ddof=1)), 6) if len(d) > 1 else "",
                    delta_margin=DELTA,
                    p_tost=round(p_tost, 6),
                    equivalence=eq,
                    mde_80pct_power=round(m, 6),
                    powered_for_A1_effect=bool(m <= 0.0102) if np.isfinite(m) else "",
                    timestamp=now(),
                ))

    write_csv(RESULTS / "tost_equivalence.csv", rows)
    print(f"\n====== TOST (margin +/- {DELTA} AUPRC, PM) ======")
    for r in rows:
        print(f"  {r['study']:18s} {r['encoder']:25s} {r['quantum']:10s} "
              f"n={r['n_obs']:3d} gap={r['mean_gap']:+.4f} "
              f"p_tost={r['p_tost']:.4f} {r['equivalence']:11s} "
              f"MDE={r['mde_80pct_power']:.4f}")


if __name__ == "__main__":
    main()
