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
from src.gpu_ready.classifier import EmbeddingClassifierT
from src.gpu_ready.trainer import train_one_gpu, predict_probs
from src.gpu_ready.data import find_cache, load_cache, make_or_load_folds
from src.metrics import compute_metrics

DEPTHS = [1, 2, 4, 8, 16]
EPOCHS = 12
STAT_SEED = 20260612


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="gte_small_onnx")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    cli = ap.parse_args()

    device = torch.device(cli.device)
    cache_dir = Path(cli.cache_dir)
    enc, d_enc = cli.encoder, ENCODERS_D[cli.encoder]
    run_csv = RESULTS / "depth_study.csv"
    grad_csv = RESULTS / "depth_grad_stats.csv"
    stats_csv = RESULTS / "depth_matched_control.csv"
    rng = np.random.default_rng(STAT_SEED)

    tr_emb, tr_y = load_cache(find_cache(cache_dir, enc, "train"), device)
    pm_emb, pm_y = load_cache(find_cache(cache_dir, enc, "test_pm"), device)
    nat_emb, nat_y = load_cache(find_cache(cache_dir, enc, "test_nat"), device)
    y_all = tr_y.cpu().numpy()
    folds = make_or_load_folds(y_all, SPLITS, f"train1024_{enc}", cli.folds)
    ys = {"pm": pm_y.cpu().numpy(), "nat": nat_y.cpu().numpy()}

    probs_q: dict = {d: {} for d in DEPTHS}
    probs_c: dict = {}
    t0 = time.time()

    def run_cell(model, mt, depth, seed, f_i, tr_idx, va_idx, track):
        tag = f"depth{depth}_{mt}_{enc}_f{f_i}_s{seed}"
        res = train_one_gpu(
            model, mt, tr_emb[tr_idx], tr_y[tr_idx],
            tr_emb[va_idx], tr_y[va_idx], device,
            epochs=EPOCHS, seed=seed, ckpt_path=CKPTS / f"{tag}.pt",
            track_grads=track, verbose=False,
        )
        here = {}
        for split, (emb_t, y_t) in (("pm", (pm_emb, ys["pm"])),
                                    ("nat", (nat_emb, ys["nat"]))):
            p_t = predict_probs(model, emb_t)
            m_t = compute_metrics(y_t.tolist(), p_t.tolist(),
                                  threshold=res.threshold, beta=0.5)
            here[split] = p_t
            append_csv(run_csv, dict(
                encoder=enc, model=mt, q_depth=depth, seed=seed, fold=f_i,
                split=split, auprc=round(m_t.auprc, 6), f1=round(m_t.f1, 6),
                sel_auprc=round(res.best_auprc, 6), best_epoch=res.best_epoch,
                n_params=res.n_params, threshold=round(res.threshold, 6),
                timestamp=now()))
        if res.grad_stats:
            for g in res.grad_stats:
                append_csv(grad_csv, dict(
                    encoder=enc, model=mt, q_depth=depth, seed=seed, fold=f_i,
                    **{k: (f"{v:.3e}" if isinstance(v, float) else v)
                       for k, v in g.items()}, timestamp=now()))
        return here, res

    for seed in range(cli.seeds):
        for f_i, (tr_idx, va_idx) in enumerate(folds):
            # control: depth-independent — one run per (seed, fold)
            mc = EmbeddingClassifierT(bert_dim=d_enc, model_type="vqc-claqs-classical",
                                      n_qubits=8, q_depth=8, n_chunks=1)
            here_c, res_c = run_cell(mc, "vqc-claqs-classical", 0, seed, f_i,
                                     tr_idx, va_idx, None)
            probs_c[(seed, f_i)] = here_c
            for depth in DEPTHS:
                mq = EmbeddingClassifierT(bert_dim=d_enc, model_type="qnn",
                                          n_qubits=8, q_depth=depth, n_chunks=1)
                here_q, res_q = run_cell(mq, "qnn", depth, seed, f_i,
                                         tr_idx, va_idx, "qlayer.weights")
                probs_q[depth][(seed, f_i)] = here_q
                gv = res_q.grad_stats[-1]["grad_var"] if res_q.grad_stats else float("nan")
                print(f"  s{seed} f{f_i} depth={depth:2d}  "
                      f"sel={res_q.best_auprc:.4f}  grad_var={gv:.2e}")

    # matched-control gap per depth
    rows = []
    for depth in DEPTHS:
        keys = sorted(set(probs_q[depth]) & set(probs_c))
        for split in ("pm", "nat"):
            y = ys[split]
            Pq = [probs_q[depth][k][split] for k in keys]
            Pc = [probs_c[k][split] for k in keys]
            r = matched_control_row(enc, split, y, Pq, Pc, rng)
            r["q_depth"] = depth
            rows.append(r)
    write_csv(stats_csv, rows)

    print("\n====== DEPTH STUDY (PM) ======")
    for r in rows:
        if r["split"] == "pm":
            print(f"  depth={r['q_depth']:2d}  q={r['mean_q']:.4f} c={r['mean_c']:.4f} "
                  f"d={r['delta_auprc']:+.4f} CI[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] "
                  f"p={r['perm_p_two_sided']:.4f}")
    print(f"wall-clock: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
