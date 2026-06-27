
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parents[1]                        # cloud_service/
STRONGER = CLOUD / "experiment_stronger_old"   # fuller stats (TOST, verdict_for)
sys.path.insert(0, str(CLOUD))

# import experiment_stronger_old/common.py by explicit path (avoids the name clash
# with experiments/experiment_robust/common.py, also called `common`)
_spec = importlib.util.spec_from_file_location("stronger_common", STRONGER / "common.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

from src.gpu_ready.classifier import EmbeddingClassifierT          # noqa: E402
from src.gpu_ready.trainer import train_one_gpu, predict_probs     # noqa: E402
from src.gpu_ready.data import (                                   # noqa: E402
    find_cache, load_cache, make_or_load_folds, inner_split,
)
from src.metrics import compute_metrics                            # noqa: E402

RESULTS = HERE / "results"
CKPTS = HERE / "checkpoints"

ENCODERS = ["distilbert"]                       # 768-dim; only dim with an exact 3x256 split
# regime: (tag, n_qubits, n_chunks, proj_mode)
REGIMES = [
    ("learned256", 8, 1, "learned"),
    ("noproj",     8, 3, "none"),
    ("frozen256",  8, 1, "frozen"),
]
N_QUBITS = 8
Q_DEPTH = 4
EPOCHS = 12
CONTROL = "vqc-claqs-classical"
QUANTUM = "vqc-claqs"
STAT_SEED = 20260623
PROJ_SEED_BASE = 70000                          # frozen J-L projection seed base

# pre-enumerated sign matrix for the exact paired permutation test (n=15)
_N = 15
_SIGNS = ((np.arange(2 ** _N)[:, None] >> np.arange(_N)) & 1).astype(np.int8) * 2 - 1


def exact_sign_perm_p(diffs: np.ndarray) -> float:
    """Two-sided exact paired sign-flip permutation p (all 2^n flips when n=15)."""
    d = np.asarray(diffs, dtype=float)
    if len(d) == _N:
        signs = _SIGNS
    else:                                       # fall back to random flips
        rng = np.random.default_rng(STAT_SEED)
        signs = rng.integers(0, 2, (20000, len(d))) * 2 - 1
    obs = abs(d.mean())
    stats = np.abs(signs @ d) / len(d)
    return float(np.mean(stats >= obs - 1e-12))


def boot_ci(diffs: np.ndarray, rng, b: int = 2000) -> tuple[float, float]:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    means = np.array([d[rng.integers(0, n, n)].mean() for _ in range(b)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def cell(encoder, regime, n_qubits, n_chunks, proj_mode, split, dq, dc, rng) -> dict:
    """One matched-control row from paired per-run AUPRCs dq, dc (len 15)."""
    diffs = dq - dc
    delta = float(diffs.mean())
    lo, hi = boot_ci(diffs, rng)
    perm_p = exact_sign_perm_p(diffs)
    dz = C.cohens_dz(list(diffs))
    p_tost, mde = C.tost_paired(diffs)
    finite = p_tost == p_tost
    return {
        "encoder": encoder, "regime": regime, "proj_mode": proj_mode,
        "n_qubits": n_qubits, "n_chunks": n_chunks,
        "split": split, "n_obs": len(diffs),
        "mean_q": round(float(dq.mean()), 6), "mean_c": round(float(dc.mean()), 6),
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=ENCODERS)
    ap.add_argument("--regimes", nargs="+", default=None,
                    help="subset like learned256 noproj frozen256; default = all three")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--device", default="cpu",
                    help="cpu is faster than cuda for the noiseless statevector path")
    ap.add_argument("--cache-dir", default=str(C.DEFAULT_CACHE))
    cli = ap.parse_args()

    regimes = REGIMES
    if cli.regimes:
        want = set(cli.regimes)
        regimes = [r for r in REGIMES if r[0] in want]
    device = torch.device(cli.device)
    cache_dir = Path(cli.cache_dir)
    rng = np.random.default_rng(STAT_SEED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    run_csv = RESULTS / "projection_role_runs.csv"
    mc_csv = RESULTS / "projection_role_matched_control.csv"
    mc_rows: list[dict] = []
    t0 = time.time()

    print(f"== projection_role | 8 qubits q_depth={Q_DEPTH} | {QUANTUM} vs {CONTROL} "
          f"| encoders={cli.encoders} | regimes={[r[0] for r in regimes]} "
          f"| seeds={cli.seeds} folds={cli.folds} device={cli.device} ==")

    for enc in cli.encoders:
        if enc not in C.ENCODERS_D:
            print(f"  [skip] unknown encoder {enc}"); continue
        d_enc = C.ENCODERS_D[enc]
        try:
            tr_emb, tr_y = load_cache(find_cache(cache_dir, enc, "train"), device)
            pm_emb, pm_y = load_cache(find_cache(cache_dir, enc, "test_pm"), device)
            nat_emb, nat_y = load_cache(find_cache(cache_dir, enc, "test_nat"), device)
        except Exception as e:
            print(f"  [skip] {enc}: cache load failed ({e})"); continue

        y_all = tr_y.cpu().numpy()
        folds = make_or_load_folds(y_all, C.SPLITS, f"train1024_{enc}", cli.folds)
        y_pm, y_nat = pm_y.cpu().numpy(), nat_y.cpu().numpy()
        print(f"\n=== {enc} d={d_enc} train_pos={y_all.mean():.4f} ===")

        for (rtag, n_qubits, n_chunks, proj_mode) in regimes:
            width = n_chunks * (2 ** n_qubits)
            if proj_mode == "none" and width != d_enc:
                print(f"  [skip] {rtag} on {enc}: no-projection needs width({width})==d_enc({d_enc})")
                continue
            # per-arm AUPRC keyed (seed, fold) for each split -> the n=15 paired vectors
            acc = {QUANTUM: {}, CONTROL: {}}
            for arm in (QUANTUM, CONTROL):
                for seed in range(cli.seeds):
                    for f_i, (tr_idx, va_idx) in enumerate(folds):
                        tr_idx = np.asarray(tr_idx); va_idx = np.asarray(va_idx)
                        sel_tr, sel_va = inner_split(tr_idx, y_all)   # nested selection
                        # frozen J-L map: same draw for both arms at this (seed, fold)
                        pseed = (PROJ_SEED_BASE + seed * 1000 + f_i
                                 if proj_mode == "frozen" else None)
                        model = EmbeddingClassifierT(
                            bert_dim=d_enc, model_type=arm,
                            n_qubits=n_qubits, q_depth=Q_DEPTH, n_chunks=n_chunks,
                            proj_mode=proj_mode, proj_seed=pseed)
                        tag = f"pr_{enc}_{rtag}_{arm}_s{seed}_f{f_i}"
                        res = train_one_gpu(
                            model, arm, tr_emb[sel_tr], tr_y[sel_tr],
                            tr_emb[sel_va], tr_y[sel_va], device,
                            epochs=cli.epochs, seed=seed, ckpt_path=CKPTS / f"{tag}.pt",
                            verbose=False)
                        thr = res.threshold
                        scored = {
                            "cv24": (predict_probs(model, tr_emb[va_idx]), y_all[va_idx]),
                            "nat":  (predict_probs(model, nat_emb), y_nat),
                            "pm":   (predict_probs(model, pm_emb), y_pm),
                        }
                        for split, (p_t, y_t) in scored.items():
                            ap_i = float(average_precision_score(y_t, p_t))
                            mm = compute_metrics(y_t.tolist(), p_t.tolist(),
                                                 threshold=thr, beta=0.5)
                            acc[arm].setdefault((seed, f_i), {})[split] = ap_i
                            C.append_csv(run_csv, dict(
                                encoder=enc, regime=rtag, proj_mode=proj_mode,
                                n_qubits=n_qubits, n_chunks=n_chunks, model=arm,
                                seed=seed, fold=f_i, split=split,
                                auprc=round(ap_i, 6), f1=round(mm.f1, 6),
                                threshold=round(thr, 6),
                                best_epoch=getattr(res, "best_epoch", -1),
                                n_params=res.n_params, timestamp=C.now()))
                print(f"  {rtag:11s} {arm:22s} done ({cli.seeds}x{cli.folds})")

            # fold-level paired n=15 matched-control stats per split
            keys = sorted(set(acc[QUANTUM]) & set(acc[CONTROL]))
            for split in ("cv24", "nat", "pm"):
                dq = np.array([acc[QUANTUM][k][split] for k in keys])
                dc = np.array([acc[CONTROL][k][split] for k in keys])
                r = cell(enc, rtag, n_qubits, n_chunks, proj_mode, split, dq, dc, rng)
                mc_rows.append(r)
                if split == "cv24":
                    print(f"    [cv24] {rtag:11s} q={r['mean_q']:.4f} c={r['mean_c']:.4f} "
                          f"d={r['delta_auprc']:+.4f} "
                          f"CI[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] "
                          f"p={r['perm_p_two_sided']:.3f} n={r['n_obs']}")

    # Bonferroni + Holm across the cv24 family (regimes x encoders)
    cv = [r for r in mc_rows if r["split"] == "cv24"]
    bonf = 0.05 / max(len(cv), 1)
    ranks, passes = C.holm_step_down([r["perm_p_two_sided"] for r in cv])
    for i, r in enumerate(cv):
        r["bonf_alpha"] = round(bonf, 6)
        r["bonf_pass"] = bool(r["perm_p_two_sided"] <= bonf and r["delta_auprc"] > 0)
        r["holm_rank"], r["holm_pass"] = ranks[i], bool(passes[i] and r["delta_auprc"] > 0)
        r["verdict"] = C.verdict_for(r)
    for r in mc_rows:
        for k in ("bonf_alpha", "bonf_pass", "holm_rank", "holm_pass", "verdict"):
            r.setdefault(k, "")
    C.write_csv(mc_csv, mc_rows)

    print(f"\n====== matched control (cv24 primary, Bonferroni alpha={bonf:.5f}) ======")
    for r in sorted(cv, key=lambda x: (x["encoder"], x["regime"])):
        print(f"  {r['encoder']:12s} {r['regime']:11s} "
              f"q={r['mean_q']:.4f} c={r['mean_c']:.4f} d={r['delta_auprc']:+.4f} "
              f"CI[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] "
              f"p={r['perm_p_two_sided']:.3f} dz={r['cohens_dz']:+.2f} "
              f"p_tost={r['p_tost']} '{r['verdict']}'")
    print(f"\nwall-clock: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
