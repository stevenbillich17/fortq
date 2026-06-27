"""
Run from cloud_service/:
  ..\\venv\\Scripts\\python.exe experiments\\experiment_data_efficiency\\run_data_efficiency.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parents[1]
ROBUST = CLOUD / "experiments" / "experiment_robust"
sys.path.insert(0, str(CLOUD))
sys.path.insert(0, str(ROBUST))

from common import (  # noqa: E402  (experiment_robust/common.py)
    DEFAULT_CACHE, SPLITS, ENCODERS_D, matched_control_row, write_csv,
    append_csv, now,
)
from src.gpu_ready.classifier import EmbeddingClassifierT  # noqa: E402
from src.gpu_ready.trainer import train_one_gpu, predict_probs  # noqa: E402
from src.gpu_ready.data import (  # noqa: E402
    find_cache, load_cache, make_or_load_folds, inner_split,
)
from src.metrics import compute_metrics  # noqa: E402

RESULTS = HERE / "results"
CKPTS = HERE / "checkpoints"

M_SIZES = [32, 64, 128, 256, 512]          # capped by the ~655-row inner-train pool
ENCODERS = ["distilbert", "gte_small_onnx", "bge_small_en_v15_onnx", "e5_small_v2_onnx"]
SPLIT_NAMES = ("cv24", "nat", "pm")        # cv24 = primary, nat = secondary, pm = cautionary
EPOCHS = 12
N_QUBITS = 8
Q_DEPTH = 8
N_CHUNKS = 1
STAT_SEED = 20260615


def stratified_subsample(pool_idx: np.ndarray, labels: np.ndarray, m: int,
                         rng: np.random.Generator) -> np.ndarray:
    """Draw m indices from pool_idx preserving the pool's class balance."""
    y = labels[pool_idx]
    pos = pool_idx[y == 1]
    neg = pool_idx[y == 0]
    p_rate = len(pos) / len(pool_idx)
    m_pos = int(round(m * p_rate))
    m_pos = max(1, min(m_pos, len(pos)))          # at least 1 positive
    m_neg = m - m_pos
    m_neg = max(1, min(m_neg, len(neg)))
    sel = np.concatenate([
        rng.choice(pos, size=m_pos, replace=False),
        rng.choice(neg, size=m_neg, replace=False),
    ])
    rng.shuffle(sel)
    return sel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=ENCODERS)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    cli = ap.parse_args()

    device = torch.device(cli.device)
    cache_dir = Path(cli.cache_dir)
    rng = np.random.default_rng(STAT_SEED)
    run_csv = RESULTS / "data_efficiency_runs.csv"
    gap_csv = RESULTS / "data_efficiency_matched_control.csv"
    arm_csv = RESULTS / "data_efficiency_arm_means.csv"
    gap_rows, arm_rows = [], []
    t0 = time.time()

    for enc in cli.encoders:
        d_enc = ENCODERS_D[enc]
        tr_emb, tr_y = load_cache(find_cache(cache_dir, enc, "train"), device)
        pm_emb, pm_y = load_cache(find_cache(cache_dir, enc, "test_pm"), device)
        nat_emb, nat_y = load_cache(find_cache(cache_dir, enc, "test_nat"), device)
        y_all = tr_y.cpu().numpy()

        # nested held-out: outer fold-0 val = frozen 24% test (cv24); selection on an
        # inner split of the fold-0 train rows; subsample training from the inner-train.
        folds = make_or_load_folds(y_all, SPLITS, f"train1024_{enc}", 5)
        tr_idx, va_idx = (np.asarray(folds[0][0]), np.asarray(folds[0][1]))
        sel_tr, sel_va = inner_split(tr_idx, y_all)
        sel_va_emb, sel_va_y = tr_emb[sel_va], tr_y[sel_va]
        cv24_emb, cv24_y = tr_emb[va_idx], tr_y[va_idx]
        ys = {"cv24": y_all[va_idx], "pm": pm_y.cpu().numpy(), "nat": nat_y.cpu().numpy()}
        test_sets = {"cv24": cv24_emb, "pm": pm_emb, "nat": nat_emb}
        print(f"\n=== {enc} | inner_train={len(sel_tr)} (pos {y_all[sel_tr].mean():.3f}) "
              f"| inner_val={len(sel_va)} (pos {y_all[sel_va].mean():.3f}) "
              f"| cv24_test={len(va_idx)} (pos {ys['cv24'].mean():.3f}) ===")

        # probs_q[m][seed][split], probs_c[m][seed][split]
        probs_q: dict = {m: {} for m in M_SIZES}
        probs_c: dict = {m: {} for m in M_SIZES}

        for m in M_SIZES:
            if m > len(sel_tr):
                continue
            for seed in range(cli.seeds):
                sub = stratified_subsample(sel_tr, y_all, m, rng)
                sub_emb, sub_y = tr_emb[sub], tr_y[sub]
                for mt in ("vqc-claqs", "vqc-claqs-classical"):
                    model = EmbeddingClassifierT(
                        bert_dim=d_enc, model_type=mt,
                        n_qubits=N_QUBITS, q_depth=Q_DEPTH, n_chunks=N_CHUNKS)
                    tag = f"de_{enc}_m{m}_{mt}_s{seed}"
                    res = train_one_gpu(
                        model, mt, sub_emb, sub_y, sel_va_emb, sel_va_y, device,
                        epochs=EPOCHS, seed=seed, ckpt_path=CKPTS / f"{tag}.pt",
                        verbose=False)
                    here = {}
                    for split in SPLIT_NAMES:
                        p_t = predict_probs(model, test_sets[split])
                        here[split] = p_t
                        mm = compute_metrics(ys[split].tolist(), p_t.tolist(),
                                             threshold=res.threshold, beta=0.5)
                        append_csv(run_csv, dict(
                            encoder=enc, model=mt, m=m, seed=seed, split=split,
                            auprc=round(mm.auprc, 6), f1=round(mm.f1, 6),
                            sel_auprc=round(res.best_auprc, 6),
                            n_params=res.n_params, threshold=round(res.threshold, 6),
                            timestamp=now()))
                    (probs_q if mt == "vqc-claqs" else probs_c)[m][seed] = here
                print(f"  m={m:4d} done ({cli.seeds} seeds x 2 arms)")

            # matched-control gap + arm means at this m
            seeds_done = sorted(set(probs_q[m]) & set(probs_c[m]))
            for split in SPLIT_NAMES:
                y = ys[split]
                Pq = [probs_q[m][s][split] for s in seeds_done]
                Pc = [probs_c[m][s][split] for s in seeds_done]
                r = matched_control_row(enc, split, y, Pq, Pc, rng)
                r["m"] = m
                gap_rows.append(r)
                arm_rows.append(dict(encoder=enc, m=m, split=split,
                                     mean_q=r["mean_q"], mean_c=r["mean_c"],
                                     delta=r["delta_auprc"],
                                     ci_lo=r["boot_ci_lo"], ci_hi=r["boot_ci_hi"],
                                     p=r["perm_p_two_sided"], dz=r["cohens_dz"],
                                     n_seeds=len(seeds_done)))
                if split == "cv24":
                    print(f"    [cv24] m={m:4d}  q={r['mean_q']:.4f} c={r['mean_c']:.4f} "
                          f"d={r['delta_auprc']:+.4f} "
                          f"CI[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] "
                          f"p={r['perm_p_two_sided']:.3f}")

    write_csv(gap_csv, gap_rows)
    write_csv(arm_csv, arm_rows)
    print(f"\nwall-clock: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
