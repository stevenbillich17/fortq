from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import (
    RESULTS, CKPTS, SPLITS, DEFAULT_CACHE, TOP3, ENCODERS_D,
    append_csv, now,
)
from src.gpu_ready.classifier import EmbeddingClassifierT
from src.gpu_ready.trainer import train_one_gpu, predict_probs
from src.gpu_ready.data import find_cache, load_cache, make_or_load_folds
from src.metrics import compute_metrics

NOISE_LEVELS = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3]
Q_HEADS = [("qnn", 1), ("vqc-claqs", 4)]
EPOCHS = 12


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=TOP3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--skip-exists", action="store_true", default=True)
    cli = ap.parse_args()

    device = torch.device(cli.device)
    cache_dir = Path(cli.cache_dir)
    run_csv = RESULTS / "noise_training_gpu.csv"
    done: set = set()
    if run_csv.exists():
        import csv as _csv
        with run_csv.open() as fh:
            for row in _csv.DictReader(fh):
                done.add((row["encoder"], row["model"], row["noise_p"],
                          row["fold"], row["split"]))

    t0 = time.time()
    for enc in cli.encoders:
        d_enc = ENCODERS_D[enc]
        tr_emb, tr_y = load_cache(find_cache(cache_dir, enc, "train"), device)
        pm_emb, pm_y = load_cache(find_cache(cache_dir, enc, "test_pm"), device)
        nat_emb, nat_y = load_cache(find_cache(cache_dir, enc, "test_nat"), device)
        y_all = tr_y.cpu().numpy()
        folds = make_or_load_folds(y_all, SPLITS, f"train1024_{enc}", cli.folds)
        ys = {"pm": pm_y.cpu().numpy(), "nat": nat_y.cpu().numpy()}

        def cell(model, mt, noise_p, f_i, tr_idx, va_idx):
            key = (enc, mt, str(noise_p), str(f_i), "cv_val")
            if key in done:
                print(f"  SKIP {enc} {mt} p={noise_p} f{f_i}")
                return
            tag = f"noise{noise_p}_{mt}_{enc}_f{f_i}_s{cli.seed}"
            res = train_one_gpu(
                model, mt, tr_emb[tr_idx], tr_y[tr_idx],
                tr_emb[va_idx], tr_y[va_idx], device,
                epochs=EPOCHS, seed=cli.seed,
                ckpt_path=CKPTS / f"{tag}.pt", verbose=False,
            )
            base = dict(encoder=enc, model=mt, noise_p=noise_p, fold=f_i,
                        seed=cli.seed, threshold=round(res.threshold, 6),
                        best_epoch=res.best_epoch)
            append_csv(run_csv, {**base, "split": "cv_val",
                                 "auprc": round(res.best_auprc, 6),
                                 "f1": round(res.f1, 6), "timestamp": now()})
            for split, (emb_t, y_t) in (("pm", (pm_emb, ys["pm"])),
                                        ("nat", (nat_emb, ys["nat"]))):
                p_t = predict_probs(model, emb_t)
                m_t = compute_metrics(y_t.tolist(), p_t.tolist(),
                                      threshold=res.threshold, beta=0.5)
                append_csv(run_csv, {**base, "split": split,
                                     "auprc": round(m_t.auprc, 6),
                                     "f1": round(m_t.f1, 6), "timestamp": now()})
            print(f"  {enc} {mt:12s} p={noise_p:<6} f{f_i} "
                  f"cv={res.best_auprc:.4f}  [{(time.time()-t0)/60:.0f} min]")

        for f_i, (tr_idx, va_idx) in enumerate(folds):
            # classical control once per fold (noise-independent)
            mc = EmbeddingClassifierT(bert_dim=d_enc,
                                      model_type="vqc-claqs-classical",
                                      n_qubits=8, q_depth=8, n_chunks=4)
            cell(mc, "vqc-claqs-classical", 0.0, f_i, tr_idx, va_idx)
            for p in NOISE_LEVELS:
                for mt, nc in Q_HEADS:
                    mq = EmbeddingClassifierT(
                        bert_dim=d_enc, model_type=mt, n_qubits=8, q_depth=8,
                        n_chunks=nc,
                        noise_type="depolarizing" if p > 0 else "none",
                        noise_p=p,
                    )
                    cell(mq, mt, p, f_i, tr_idx, va_idx)

    print(f"\nTotal wall-clock: {(time.time() - t0) / 60:.1f} min")
    print(f"Results -> {run_csv}")


if __name__ == "__main__":
    main()
