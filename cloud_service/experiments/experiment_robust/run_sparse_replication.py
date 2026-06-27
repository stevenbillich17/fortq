from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import (
    RESULTS, CKPTS, SPLITS, DEFAULT_CACHE, ENCODERS_D,
    matched_control_row, write_csv, append_csv, now,
)
from src.gpu_ready.classifier import SparseAngleClassifier
from src.gpu_ready.trainer import train_one_gpu, predict_probs
from src.gpu_ready.data import find_cache, load_cache, make_or_load_folds
from src.metrics import compute_metrics

MODELS = ["vqc-sparse", "classical-sparse", "classical-sparse-matched"]
PROJ_SEEDS = [42, 1337, 20260612]      # 42 = the original study's pattern
N_QUBITS, Q_DEPTH, K_SPARSE, EPOCHS = 8, 10, 48, 12
STAT_SEED = 20260612


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["distilbert", "gte_small_onnx"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    cli = ap.parse_args()

    device = torch.device(cli.device)
    cache_dir = Path(cli.cache_dir)
    run_csv = RESULTS / "sparse_replication.csv"
    stats_csv = RESULTS / "sparse_replication_stats.csv"
    rng = np.random.default_rng(STAT_SEED)

    probs: dict = {}
    ys: dict = {}
    t0 = time.time()

    for enc in cli.encoders:
        d_enc = ENCODERS_D[enc]
        tr_emb, tr_y = load_cache(find_cache(cache_dir, enc, "train"), device)
        pm_emb, pm_y = load_cache(find_cache(cache_dir, enc, "test_pm"), device)
        nat_emb, nat_y = load_cache(find_cache(cache_dir, enc, "test_nat"), device)
        y_all = tr_y.cpu().numpy()
        folds = make_or_load_folds(y_all, SPLITS, f"train1024_{enc}", 5)
        sel_tr, sel_va = folds[0]            # fair 24.2 % selection split
        ys[enc] = {"pm": pm_y.cpu().numpy(), "nat": nat_y.cpu().numpy()}
        probs[enc] = {m: {} for m in MODELS}
        print(f"\n=== {enc} d={d_enc}  sel split: {len(sel_tr)}/{len(sel_va)} "
              f"(pos {y_all[sel_va].mean():.3f}) ===")

        for proj_seed in PROJ_SEEDS:
            for seed in range(cli.seeds):
                for mt in MODELS:
                    tag = f"sparse_{mt}_{enc}_p{proj_seed}_s{seed}"
                    model = SparseAngleClassifier(
                        mt, in_features=d_enc, n_qubits=N_QUBITS,
                        q_depth=Q_DEPTH, k_sparse=K_SPARSE, proj_seed=proj_seed,
                    )
                    res = train_one_gpu(
                        model, mt,
                        tr_emb[sel_tr], tr_y[sel_tr],
                        tr_emb[sel_va], tr_y[sel_va],
                        device, epochs=EPOCHS, seed=seed,
                        ckpt_path=CKPTS / f"{tag}.pt", verbose=False,
                    )
                    rec = dict(encoder=enc, model=mt, proj_seed=proj_seed,
                               seed=seed, sel_auprc=round(res.best_auprc, 6),
                               threshold=round(res.threshold, 6),
                               n_params=res.n_params, best_epoch=res.best_epoch)
                    here = {}
                    for split, (emb_t, y_t) in (("pm", (pm_emb, ys[enc]["pm"])),
                                                ("nat", (nat_emb, ys[enc]["nat"]))):
                        p_t = predict_probs(model, emb_t)
                        m_t = compute_metrics(y_t.tolist(), p_t.tolist(),
                                              threshold=res.threshold, beta=0.5)
                        rec[f"{split}_auprc"] = round(m_t.auprc, 6)
                        rec[f"{split}_f1"] = round(m_t.f1, 6)
                        here[split] = p_t
                    rec["timestamp"] = now()
                    append_csv(run_csv, rec)
                    probs[enc][mt][(proj_seed, seed)] = here
                pm_now = {mt: compute_metrics(
                    ys[enc]["pm"].tolist(),
                    probs[enc][mt][(proj_seed, seed)]["pm"].tolist(),
                    threshold=0.5, beta=0.5).auprc for mt in MODELS}
                print(f"  p{proj_seed} s{seed}  pm: " + "  ".join(
                    f"{mt}={pm_now[mt]:.4f}" for mt in MODELS))

    # ---- stats: quantum vs each control, pooled + per-pattern -----------------
    rows = []
    for enc in cli.encoders:
        for ctrl in ("classical-sparse", "classical-sparse-matched"):
            keys = sorted(set(probs[enc]["vqc-sparse"]) & set(probs[enc][ctrl]))
            for split in ("pm", "nat"):
                y = ys[enc][split]
                # pooled
                Pq = [probs[enc]["vqc-sparse"][k][split] for k in keys]
                Pc = [probs[enc][ctrl][k][split] for k in keys]
                r = matched_control_row(enc, split, y, Pq, Pc, rng)
                r.update(control=ctrl, pattern="pooled")
                rows.append(r)
                # per sparsity pattern
                for ps in PROJ_SEEDS:
                    kk = [k for k in keys if k[0] == ps]
                    Pq = [probs[enc]["vqc-sparse"][k][split] for k in kk]
                    Pc = [probs[enc][ctrl][k][split] for k in kk]
                    r = matched_control_row(enc, split, y, Pq, Pc, rng)
                    r.update(control=ctrl, pattern=str(ps))
                    rows.append(r)
    write_csv(stats_csv, rows)

    print("\n====== SPARSE REPLICATION (PM, pooled) ======")
    for r in rows:
        if r["split"] == "pm" and r["pattern"] == "pooled":
            print(f"  {r['encoder']:15s} vs {r['control']:28s} "
                  f"d={r['delta_auprc']:+.4f} CI[{r['boot_ci_lo']:+.4f},"
                  f"{r['boot_ci_hi']:+.4f}] p={r['perm_p_two_sided']:.4f} "
                  f"n={r['n_obs']}")
    print(f"wall-clock: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
