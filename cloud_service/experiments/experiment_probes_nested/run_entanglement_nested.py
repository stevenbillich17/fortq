
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _probes_common import C, paired_cell, STAT_SEED                 # noqa: E402

from src.gpu_ready.classifier import EmbeddingClassifierT            # noqa: E402
from src.gpu_ready.trainer import train_one_gpu, predict_probs       # noqa: E402
from src.gpu_ready.data import (                                     # noqa: E402
    find_cache, load_cache, make_or_load_folds, inner_split,
)
from src.metrics import compute_metrics                              # noqa: E402

RESULTS = HERE / "results"
CKPTS = HERE / "checkpoints"

EPOCHS, Q_DEPTH, N_QUBITS = 12, 8, 8
ARMS = {"entangled": True, "product": False}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="gte_small_onnx")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache-dir", default=str(C.DEFAULT_CACHE))
    cli = ap.parse_args()

    device = torch.device(cli.device)
    cache_dir = Path(cli.cache_dir)
    enc, d_enc = cli.encoder, C.ENCODERS_D[cli.encoder]
    rng = np.random.default_rng(STAT_SEED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    run_csv = RESULTS / "entanglement_nested_runs.csv"
    mc_csv = RESULTS / "entanglement_nested_matched_control.csv"

    tr_emb, tr_y = load_cache(find_cache(cache_dir, enc, "train"), device)
    pm_emb, pm_y = load_cache(find_cache(cache_dir, enc, "test_pm"), device)
    nat_emb, nat_y = load_cache(find_cache(cache_dir, enc, "test_nat"), device)
    y_all = tr_y.cpu().numpy()
    folds = make_or_load_folds(y_all, C.SPLITS, f"train1024_{enc}", cli.folds)
    y_pm, y_nat = pm_y.cpu().numpy(), nat_y.cpu().numpy()
    print(f"== entanglement_nested | {enc} d={d_enc} | vqc q_depth={Q_DEPTH} 8 qubits "
          f"| entangled vs product | nested cv24+nat | seeds={cli.seeds} folds={cli.folds} ==")

    acc = {a: {} for a in ARMS}
    t0 = time.time()

    for seed in range(cli.seeds):
        for f_i, (tr_idx, va_idx) in enumerate(folds):
            tr_idx = np.asarray(tr_idx); va_idx = np.asarray(va_idx)
            sel_tr, sel_va = inner_split(tr_idx, y_all)              # nested selection
            for arm, ent in ARMS.items():
                model = EmbeddingClassifierT(
                    bert_dim=d_enc, model_type="vqc", proj_dim=256,
                    n_qubits=N_QUBITS, q_depth=Q_DEPTH, entangle=ent)
                tag = f"entangle_{arm}_{enc}_f{f_i}_s{seed}"
                res = train_one_gpu(model, f"vqc-{arm}", tr_emb[sel_tr], tr_y[sel_tr],
                                    tr_emb[sel_va], tr_y[sel_va], device,
                                    epochs=cli.epochs, seed=seed,
                                    ckpt_path=CKPTS / f"{tag}.pt", verbose=False)
                out = {}
                for split, (p_t, y_t) in (("cv24", (predict_probs(model, tr_emb[va_idx]), y_all[va_idx])),
                                          ("nat", (predict_probs(model, nat_emb), y_nat)),
                                          ("pm", (predict_probs(model, pm_emb), y_pm))):
                    ap_i = float(average_precision_score(y_t, p_t))
                    mm = compute_metrics(y_t.tolist(), p_t.tolist(), threshold=res.threshold, beta=0.5)
                    out[split] = ap_i
                    C.append_csv(run_csv, dict(
                        encoder=enc, arm=arm, seed=seed, fold=f_i, split=split,
                        auprc=round(ap_i, 6), f1=round(mm.f1, 6), sel_auprc=round(res.best_auprc, 6),
                        threshold=round(res.threshold, 6), timestamp=C.now()))
                acc[arm][(seed, f_i)] = out
            print(f"  s{seed} f{f_i}  entangled={acc['entangled'][(seed,f_i)]['cv24']:.4f} "
                  f"product={acc['product'][(seed,f_i)]['cv24']:.4f}")

    keys = sorted(set(acc["entangled"]) & set(acc["product"]))
    mc_rows = []
    for split in ("cv24", "nat", "pm"):
        dq = np.array([acc["entangled"][k][split] for k in keys])
        dc = np.array([acc["product"][k][split] for k in keys])
        mc_rows.append(paired_cell(split, dq, dc, rng, encoder=enc,
                                   comparison="entangled_minus_product"))
    for r in mc_rows:
        r["verdict"] = C.verdict_for(r)
    C.write_csv(mc_csv, mc_rows)

    print("\n====== ENTANGLEMENT ABLATION (entangled - product) ======")
    for r in mc_rows:
        print(f"  {r['split']:4s}  d={r['delta_auprc']:+.4f} "
              f"CI[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] "
              f"p={r['perm_p_two_sided']:.3f} dz={r['cohens_dz']:+.2f} n={r['n_obs']} '{r['verdict']}'")
    print(f"\nwall-clock: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
