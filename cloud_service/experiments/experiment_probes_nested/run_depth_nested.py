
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

DEPTHS = [1, 2, 4, 8, 16]
EPOCHS = 12
N_QUBITS = 8
CONTROL = "vqc-claqs-classical"
QUANTUM = "qnn"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="gte_small_onnx")
    ap.add_argument("--depths", nargs="+", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cache-dir", default=str(C.DEFAULT_CACHE))
    cli = ap.parse_args()

    depths = cli.depths or DEPTHS
    device = torch.device(cli.device)
    cache_dir = Path(cli.cache_dir)
    enc, d_enc = cli.encoder, C.ENCODERS_D[cli.encoder]
    rng = np.random.default_rng(STAT_SEED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    run_csv = RESULTS / "depth_nested_runs.csv"
    grad_csv = RESULTS / "depth_nested_grad_stats.csv"
    mc_csv = RESULTS / "depth_nested_matched_control.csv"

    tr_emb, tr_y = load_cache(find_cache(cache_dir, enc, "train"), device)
    pm_emb, pm_y = load_cache(find_cache(cache_dir, enc, "test_pm"), device)
    nat_emb, nat_y = load_cache(find_cache(cache_dir, enc, "test_nat"), device)
    y_all = tr_y.cpu().numpy()
    folds = make_or_load_folds(y_all, C.SPLITS, f"train1024_{enc}", cli.folds)
    y_pm, y_nat = pm_y.cpu().numpy(), nat_y.cpu().numpy()
    print(f"== depth_nested | {enc} d={d_enc} | qnn{{{depths}}} vs {CONTROL} "
          f"| 8 qubits | nested cv24+nat | seeds={cli.seeds} folds={cli.folds} ==")

    acc = {"ctrl": {}, **{f"q{d}": {} for d in depths}}
    t0 = time.time()

    def fit_score(model, mt, depth, seed, f_i, sel_tr, sel_va, va_idx, track):
        tag = f"depth{depth}_{mt}_{enc}_f{f_i}_s{seed}"
        res = train_one_gpu(model, mt, tr_emb[sel_tr], tr_y[sel_tr],
                            tr_emb[sel_va], tr_y[sel_va], device,
                            epochs=cli.epochs, seed=seed,
                            ckpt_path=CKPTS / f"{tag}.pt", track_grads=track, verbose=False)
        out = {}
        for split, (p_t, y_t) in (("cv24", (predict_probs(model, tr_emb[va_idx]), y_all[va_idx])),
                                   ("nat", (predict_probs(model, nat_emb), y_nat)),
                                   ("pm", (predict_probs(model, pm_emb), y_pm))):
            ap_i = float(average_precision_score(y_t, p_t))
            mm = compute_metrics(y_t.tolist(), p_t.tolist(), threshold=res.threshold, beta=0.5)
            out[split] = ap_i
            C.append_csv(run_csv, dict(
                encoder=enc, model=mt, q_depth=depth, seed=seed, fold=f_i, split=split,
                auprc=round(ap_i, 6), f1=round(mm.f1, 6), sel_auprc=round(res.best_auprc, 6),
                best_epoch=res.best_epoch, n_params=res.n_params,
                threshold=round(res.threshold, 6), timestamp=C.now()))
        if res.grad_stats:
            for g in res.grad_stats:
                C.append_csv(grad_csv, dict(
                    encoder=enc, model=mt, q_depth=depth, seed=seed, fold=f_i,
                    **{k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in g.items()},
                    timestamp=C.now()))
        return out, res

    for seed in range(cli.seeds):
        for f_i, (tr_idx, va_idx) in enumerate(folds):
            tr_idx = np.asarray(tr_idx); va_idx = np.asarray(va_idx)
            sel_tr, sel_va = inner_split(tr_idx, y_all)              # nested selection
            mc = EmbeddingClassifierT(bert_dim=d_enc, model_type=CONTROL,
                                      n_qubits=N_QUBITS, q_depth=8, n_chunks=1)
            acc["ctrl"][(seed, f_i)], _ = fit_score(mc, CONTROL, 0, seed, f_i,
                                                    sel_tr, sel_va, va_idx, None)
            for depth in depths:
                mq = EmbeddingClassifierT(bert_dim=d_enc, model_type=QUANTUM,
                                          n_qubits=N_QUBITS, q_depth=depth, n_chunks=1)
                out, res = fit_score(mq, QUANTUM, depth, seed, f_i, sel_tr, sel_va,
                                     va_idx, "qlayer.weights")
                acc[f"q{depth}"][(seed, f_i)] = out
                gv = res.grad_stats[-1]["grad_var"] if res.grad_stats else float("nan")
                print(f"  s{seed} f{f_i} depth={depth:2d}  sel={res.best_auprc:.4f} "
                      f"cv24={out['cv24']:.4f} grad_var={gv:.2e}")

    # fold-level paired stats per depth
    mc_rows = []
    for depth in depths:
        keys = sorted(set(acc[f"q{depth}"]) & set(acc["ctrl"]))
        for split in ("cv24", "nat", "pm"):
            dq = np.array([acc[f"q{depth}"][k][split] for k in keys])
            dc = np.array([acc["ctrl"][k][split] for k in keys])
            mc_rows.append(paired_cell(split, dq, dc, rng, encoder=enc, q_depth=depth))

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

    print(f"\n====== DEPTH (cv24 primary, Bonferroni alpha={bonf:.5f}) ======")
    for r in sorted(cv, key=lambda x: x["q_depth"]):
        print(f"  depth={r['q_depth']:2d}  q={r['mean_q']:.4f} c={r['mean_c']:.4f} "
              f"d={r['delta_auprc']:+.4f} CI[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] "
              f"p={r['perm_p_two_sided']:.3f} dz={r['cohens_dz']:+.2f} '{r['verdict']}'")
    print(f"\nwall-clock: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
