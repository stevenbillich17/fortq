from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common import (
    RESULTS, CKPTS, SPLITS, DEFAULT_CACHE, TOP3, ENCODERS_D,
    matched_control_row, holm_step_down, write_csv, append_csv, now,
)
from src.gpu_ready.classifier import EmbeddingClassifierT
from src.gpu_ready.trainer import train_one_gpu, predict_probs
from src.gpu_ready.data import find_cache, load_cache, make_or_load_folds, inner_split
from src.metrics import compute_metrics

HEADS = ["vqc-claqs", "vqc-claqs-classical"]
N_QUBITS, Q_DEPTH, N_CHUNKS, EPOCHS = 8, 8, 4, 12
STAT_SEED = 20260612


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=TOP3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--nested", action="store_true",
                    help="nested CV: epoch/threshold selected on an inner split")
    ap.add_argument("--device", default="cpu",
                    help="cpu is faster than cuda for the noiseless statevector path")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    cli = ap.parse_args()

    device = torch.device(cli.device)
    protocol = "nested" if cli.nested else "kfold"
    from pathlib import Path
    cache_dir = Path(cli.cache_dir)

    cv_csv = RESULTS / "claqs4_kfold.csv"
    mc_csv = RESULTS / f"claqs4_matched_control_{protocol}.csv"
    rng = np.random.default_rng(STAT_SEED)

    # probs[(enc)][head][(seed,fold)][split] for paired stats
    all_probs: dict = {}
    all_y: dict = {}

    t0 = time.time()
    for enc in cli.encoders:
        d_enc = ENCODERS_D[enc]
        tr_emb, tr_y = load_cache(find_cache(cache_dir, enc, "train"), device)
        pm_emb, pm_y = load_cache(find_cache(cache_dir, enc, "test_pm"), device)
        nat_emb, nat_y = load_cache(find_cache(cache_dir, enc, "test_nat"), device)
        y_all = tr_y.cpu().numpy()
        folds = make_or_load_folds(y_all, SPLITS, f"train1024_{enc}", cli.folds)
        all_y[enc] = {"pm": pm_y.cpu().numpy(), "nat": nat_y.cpu().numpy()}
        all_probs[enc] = {h: {} for h in HEADS}
        print(f"\n=== {enc}  d={d_enc}  train_pos={y_all.mean():.4f}  "
              f"protocol={protocol} ===")

        for head in HEADS:
            for seed in range(cli.seeds):
                for f_i, (tr_idx, va_idx) in enumerate(folds):
                    tag = f"claqs4_{protocol}_{head}_{enc}_f{f_i}_s{seed}"
                    ckpt = CKPTS / f"{tag}.pt"

                    if cli.nested:
                        sel_tr, sel_va = inner_split(tr_idx, y_all)
                    else:
                        sel_tr, sel_va = tr_idx, va_idx

                    model = EmbeddingClassifierT(
                        bert_dim=d_enc, model_type=head, n_qubits=N_QUBITS,
                        q_depth=Q_DEPTH, n_chunks=N_CHUNKS,
                    )
                    res = train_one_gpu(
                        model, head,
                        tr_emb[sel_tr], tr_y[sel_tr],
                        tr_emb[sel_va], tr_y[sel_va],
                        device, epochs=EPOCHS, seed=seed,
                        ckpt_path=ckpt, verbose=False,
                    )
                    thr = res.threshold

                    # outer fold-val score (with frozen threshold)
                    p_val = predict_probs(model, tr_emb[va_idx])
                    m_cv = compute_metrics(tr_y[va_idx].cpu().tolist(),
                                           p_val.tolist(), threshold=thr, beta=0.5)
                    row_base = dict(
                        encoder=enc, model=head, protocol=protocol,
                        seed=seed, fold=f_i, n_chunks=N_CHUNKS,
                        q_depth=Q_DEPTH, best_epoch=res.best_epoch,
                        threshold=round(thr, 6), n_params=res.n_params,
                    )
                    append_csv(cv_csv, {**row_base, "split": "cv_val",
                                        "auprc": round(m_cv.auprc, 6),
                                        "f1": round(m_cv.f1, 6),
                                        "timestamp": now()})

                    probs_here: dict = {}
                    for split, (emb_t, y_t) in (
                        ("pm", (pm_emb, all_y[enc]["pm"])),
                        ("nat", (nat_emb, all_y[enc]["nat"])),
                    ):
                        p_t = predict_probs(model, emb_t)
                        m_t = compute_metrics(y_t.tolist(), p_t.tolist(),
                                              threshold=thr, beta=0.5)
                        probs_here[split] = p_t
                        append_csv(cv_csv, {**row_base, "split": f"test_{split}",
                                            "auprc": round(m_t.auprc, 6),
                                            "f1": round(m_t.f1, 6),
                                            "timestamp": now()})
                    all_probs[enc][head][(seed, f_i)] = probs_here
                    print(f"  {head:22s} s{seed} f{f_i}  sel_auprc={res.best_auprc:.4f} "
                          f"cv={m_cv.auprc:.4f}  pm={compute_metrics(all_y[enc]['pm'].tolist(), probs_here['pm'].tolist(), threshold=thr, beta=0.5).auprc:.4f}")

    # ---- matched-control triangulation ---------------------------------------
    rows = []
    for enc in cli.encoders:
        keys = sorted(set(all_probs[enc][HEADS[0]]) & set(all_probs[enc][HEADS[1]]))
        for split in ("pm", "nat"):
            y = all_y[enc][split]
            Pq = [all_probs[enc]["vqc-claqs"][k][split] for k in keys]
            Pc = [all_probs[enc]["vqc-claqs-classical"][k][split] for k in keys]
            r = matched_control_row(enc, split, y, Pq, Pc, rng)
            r["protocol"] = protocol
            rows.append(r)

    pm_rows = [r for r in rows if r["split"] == "pm"]
    bonf_alpha = 0.05 / max(len(pm_rows), 1)
    ranks, passes = holm_step_down([r["perm_p_two_sided"] for r in pm_rows])
    for i, r in enumerate(pm_rows):
        r["bonf_alpha"] = round(bonf_alpha, 6)
        r["bonf_pass"] = r["perm_p_two_sided"] <= bonf_alpha and r["delta_auprc"] > 0
        r["holm_rank"], r["holm_pass"] = ranks[i], bool(passes[i]) and r["delta_auprc"] > 0
        ci_pos = r["boot_ci_lo"] > 0
        ci_neg = r["boot_ci_hi"] < 0
        dz_med = abs(r["cohens_dz"]) >= 0.5
        if ci_pos and r["holm_pass"] and dz_med:
            r["verdict"] = "quantum sig. better (triangulated)"
        elif ci_neg and dz_med:
            r["verdict"] = "classical sig. better"
        elif ci_pos and dz_med:
            r["verdict"] = "quantum better (CI+dz; fails correction)"
        else:
            r["verdict"] = "tied"
    for r in rows:
        r.setdefault("bonf_alpha", ""); r.setdefault("bonf_pass", "")
        r.setdefault("holm_rank", ""); r.setdefault("holm_pass", "")
        r.setdefault("verdict", "")
    write_csv(mc_csv, rows)

    print(f"\n====== CLAQS-4 MATCHED CONTROL ({protocol}, PM) ======")
    for r in pm_rows:
        print(f"  {r['encoder']:25s} d={r['delta_auprc']:+.4f} "
              f"CI[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] "
              f"p={r['perm_p_two_sided']:.4f} dz={r['cohens_dz']:+.2f} "
              f"n={r['n_obs']}  '{r['verdict']}'")
    print(f"wall-clock: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
