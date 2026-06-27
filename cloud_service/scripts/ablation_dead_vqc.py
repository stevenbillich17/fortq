from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import torch

from src.embed     import EmbeddingDataset, build_embedding_cache
from src.train_emb import train_one
from src.run_exp1  import CSV_COLUMNS, _git_sha, _open_csv_append, _opt_round

MODEL_TYPE = "vqc-claqs-classical"
CKPT_TAG   = "deadvqc"
EXPERIMENT = "ablation_dead_vqc"


def _train_args(epochs: int) -> argparse.Namespace:
    """Identical hyperparameters to src/run_exp1.py defaults (Experiment 1)."""
    return argparse.Namespace(
        encoder         = "distilbert-base-uncased",
        dataset_config  = "toxicchat0124",
        epochs          = epochs,
        batch_size      = 16,
        lr              = 1e-3,
        max_turns       = 1,
        max_tokens      = 128,
        proj_dim        = 32,      # overridden by eff_proj_dim for claqs models
        hidden_dim      = 8,
        n_qubits        = 8,
        q_layers        = 2,
        q_depth         = 3,
        focal_gamma     = 2.0,
        fbeta           = 0.5,
        limit           = 1024,
        seeds           = 1,
        embed_cache_dir = "runs/emb_cache",
        out_dir         = "noisy_results/checkpoints",
        n_uploads       = 4,
        n_measure       = 2,
        n_chunks        = 4,
        noise_type      = "none",
        noise_p         = 0.0,
        ckpt_tag        = CKPT_TAG,
        model_type      = MODEL_TYPE,
        run_all         = False,
        run_amp         = False,
        run_full        = False,
    )


def _row(*, seed, sha, ckpt=None, result=None, elapsed=""):
    """Build a CSV row from a fresh TrainResult or a loaded checkpoint."""
    if result is not None:
        get = lambda k, v: v
        vals = dict(
            auprc=result.best_auprc, precision=result.precision,
            recall=result.recall, f1=result.f1, ece=result.ece,
            brier=result.brier, threshold=result.threshold,
            best_epoch=result.best_epoch,
            tlf=result.train_loss_final, ttpe=result.train_time_per_epoch,
        )
    else:
        vals = dict(
            auprc=ckpt.get("best_auprc"), precision=ckpt.get("val_precision"),
            recall=ckpt.get("val_recall"), f1=ckpt.get("val_f1"),
            ece=ckpt.get("val_ece"), brier=ckpt.get("val_brier"),
            threshold=ckpt.get("val_threshold"),
            best_epoch=ckpt.get("best_epoch", ""),
            tlf=ckpt.get("train_loss_final"),
            ttpe=ckpt.get("train_time_per_epoch"),
        )
    return {
        "experiment":           EXPERIMENT,
        "model":                MODEL_TYPE,
        "seed":                 seed,
        "n_qubits":             8,
        "noise_type":           "none",
        "noise_param":          0.0,
        "eval_noise_p":         "",
        "repeat":               0,
        "val_auprc":            _opt_round(vals["auprc"]),
        "val_precision":        _opt_round(vals["precision"]),
        "val_recall":           _opt_round(vals["recall"]),
        "val_f1":               _opt_round(vals["f1"]),
        "val_ece":              _opt_round(vals["ece"]),
        "val_brier":            _opt_round(vals["brier"]),
        "threshold":            _opt_round(vals["threshold"]),
        "best_epoch":           vals["best_epoch"] if vals["best_epoch"] is not None else "",
        "train_loss_final":     _opt_round(vals["tlf"]),
        "train_time_per_epoch": _opt_round(vals["ttpe"], 2),
        "time_seconds":         elapsed,
        "git_sha":              sha,
        "timestamp":            dt.datetime.now().isoformat(timespec="seconds"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Dead-VQC ablation (classical CLAQS control).")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--output", default="noisy_results/csv/ablation_dead_vqc.csv")
    ap.add_argument("--force-retrain", action="store_true")
    cli = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ablation] device={device}  model={MODEL_TYPE}  seeds={cli.seeds}  epochs={cli.epochs}")

    args = _train_args(cli.epochs)
    train_cache, val_cache = build_embedding_cache(
        encoder_name=args.encoder, dataset_config=args.dataset_config,
        max_turns=args.max_turns, max_tokens=args.max_tokens,
        out_dir=args.embed_cache_dir, limit=args.limit, device_str=str(device),
    )
    train_ds, val_ds = EmbeddingDataset(train_cache), EmbeddingDataset(val_cache)
    n_pos = sum(train_ds.get_labels())
    print(f"[ablation] train={len(train_ds)} (pos={n_pos}, neg={len(train_ds)-n_pos})  val={len(val_ds)}")

    writer, fp = _open_csv_append(cli.output)
    sha = _git_sha()
    out_dir = Path(args.out_dir)
    t_global = time.time()

    try:
        for seed in range(cli.seeds):
            ckpt_path = out_dir / f"emb_{MODEL_TYPE}_{CKPT_TAG}_s{seed}.pt"
            if ckpt_path.exists() and not cli.force_retrain:
                print(f"[ablation] SKIP {ckpt_path.name} (exists; rebuilding row from disk)")
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                writer.writerow(_row(seed=seed, sha=sha, ckpt=ckpt))
                fp.flush()
                continue

            print(f"\n[ablation] ===== TRAIN  seed={seed}  ->  {ckpt_path.name} =====")
            t0 = time.time()
            r = train_one(args, MODEL_TYPE, train_ds, val_ds, device, seed)
            elapsed = round(time.time() - t0, 2)
            writer.writerow(_row(seed=seed, sha=sha, result=r, elapsed=elapsed))
            fp.flush()
            print(f"[ablation] DONE  seed={seed}  auprc={r.best_auprc:.4f}  "
                  f"params={r.n_params:,}  elapsed={elapsed/60:.2f} min")
    finally:
        fp.close()

    print(f"\n[ablation] all seeds processed in {(time.time()-t_global)/60:.2f} min")
    print(f"[ablation] CSV: {cli.output}")


if __name__ == "__main__":
    main()
