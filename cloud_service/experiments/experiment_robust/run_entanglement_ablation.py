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

EPOCHS, Q_DEPTH = 12, 8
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
    run_csv = RESULTS / "entanglement_ablation.csv"
    stats_csv = RESULTS / "entanglement_ablation_stats.csv"
    rng = np.random.default_rng(STAT_SEED)

    tr_emb, tr_y = load_cache(find_cache(cache_dir, enc, "train"), device)
    pm_emb, pm_y = load_cache(find_cache(cache_dir, enc, "test_pm"), device)
    nat_emb, nat_y = load_cache(find_cache(cache_dir, enc, "test_nat"), device)
    y_all = tr_y.cpu().numpy()
    folds = make_or_load_folds(y_all, SPLITS, f"train1024_{enc}", cli.folds)
    ys = {"pm": pm_y.cpu().numpy(), "nat": nat_y.cpu().numpy()}

    ARMS = {"entangled": True, "product": False}
    probs: dict = {a: {} for a in ARMS}
    t0 = time.time()

    for seed in range(cli.seeds):
        for f_i, (tr_idx, va_idx) in enumerate(folds):
            for arm, ent in ARMS.items():
                model = EmbeddingClassifierT(
                    bert_dim=d_enc, model_type="vqc", proj_dim=256,
                    n_qubits=8, q_depth=Q_DEPTH, entangle=ent,
                )
                tag = f"entangle_{arm}_{enc}_f{f_i}_s{seed}"
                res = train_one_gpu(
                    model, f"vqc-{arm}", tr_emb[tr_idx], tr_y[tr_idx],
                    tr_emb[va_idx], tr_y[va_idx], device,
                    epochs=EPOCHS, seed=seed,
                    ckpt_path=CKPTS / f"{tag}.pt", verbose=False,
                )
                here = {}
                for split, (emb_t, y_t) in (("pm", (pm_emb, ys["pm"])),
                                            ("nat", (nat_emb, ys["nat"]))):
                    p_t = predict_probs(model, emb_t)
                    m_t = compute_metrics(y_t.tolist(), p_t.tolist(),
                                          threshold=res.threshold, beta=0.5)
                    here[split] = p_t
                    append_csv(run_csv, dict(
                        encoder=enc, arm=arm, seed=seed, fold=f_i, split=split,
                        auprc=round(m_t.auprc, 6), f1=round(m_t.f1, 6),
                        sel_auprc=round(res.best_auprc, 6),
                        threshold=round(res.threshold, 6), timestamp=now()))
                probs[arm][(seed, f_i)] = here
            pm_e = compute_metrics(ys["pm"].tolist(),
                                   probs["entangled"][(seed, f_i)]["pm"].tolist(),
                                   threshold=0.5, beta=0.5).auprc
            pm_p = compute_metrics(ys["pm"].tolist(),
                                   probs["product"][(seed, f_i)]["pm"].tolist(),
                                   threshold=0.5, beta=0.5).auprc
            print(f"  s{seed} f{f_i}  entangled={pm_e:.4f}  product={pm_p:.4f}")

    rows = []
    keys = sorted(set(probs["entangled"]) & set(probs["product"]))
    for split in ("pm", "nat"):
        y = ys[split]
        Pq = [probs["entangled"][k][split] for k in keys]
        Pc = [probs["product"][k][split] for k in keys]
        r = matched_control_row(enc, split, y, Pq, Pc, rng)
        r["comparison"] = "entangled_minus_product"
        rows.append(r)
    write_csv(stats_csv, rows)

    print("\n====== ENTANGLEMENT ABLATION ======")
    for r in rows:
        print(f"  {r['split']:3s}  d={r['delta_auprc']:+.4f} "
              f"CI[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] "
              f"p={r['perm_p_two_sided']:.4f} n={r['n_obs']}")
    print(f"wall-clock: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
