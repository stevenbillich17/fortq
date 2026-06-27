"""
Qubit sweep experiment — train.py

Sweeps n_qubits in {5, 6, 7} for the top-3 encoders × best quantum head + Q3 + C1.
At n_qubits=8, parent §14 checkpoints are reused (no retraining).

The projection dimension is derived automatically by the model:
  eff_proj_dim = 2^n_qubits  (for all amplitude heads and C1)
so Linear(384→32) at 5q, Linear(384→64) at 6q, Linear(384→128) at 7q,
Linear(384→256) at 8q (§14 baseline, reused).

Per-encoder heads:
  GTE-small  → Q5 qlstm-amp + Q3 vqc-claqs + C1 vqc-claqs-classical
  E5-small   → Q1 qnn       + C1 vqc-claqs-classical
  BGE-small  → Q2 vqc-amp   + Q3 vqc-claqs + C1 vqc-claqs-classical

Run:
  venv\\Scripts\\python.exe -m experiment_multiple_model_qubits_sweep.train
  venv\\Scripts\\python.exe -m experiment_multiple_model_qubits_sweep.train --qubits 5 6
  venv\\Scripts\\python.exe -m experiment_multiple_model_qubits_sweep.train --encoders gte_small_onnx
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import subprocess
import time
from pathlib import Path

import torch

from src.embed import EmbeddingDataset
from src.train_emb import train_one

from experiment_multiple_models.onnx_encoders import ENCODERS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PARENT_ROOT = Path("experiment_multiple_models")
ROOT        = Path("experiment_multiple_model_qubits_sweep")
CACHE_DIR   = PARENT_ROOT / "cache"
PARENT_CKPT = PARENT_ROOT / "checkpoints"   # §14 n_qubits=8 checkpoints
CKPT_DIR    = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
CSV_PATH    = RESULTS_DIR / "qubits_sweep_train.csv"

# Qubit counts to sweep; 8 is the §14 baseline (reused from parent)
QUBIT_SWEEP = [5, 6, 7, 8]

# Per-encoder: (model_type, group_label)
ENCODER_HEADS: dict[str, list[tuple[str, str]]] = {
    "gte_small_onnx": [
        ("qlstm-amp",           "Q5_qlstm_amp"),
        ("vqc-claqs",           "Q3_vqc_claqs"),
        ("vqc-claqs-classical", "C1_classical_control"),
    ],
    "e5_small_v2_onnx": [
        ("qnn",                 "Q1_qnn"),
        ("vqc-claqs-classical", "C1_classical_control"),
    ],
    "bge_small_en_v15_onnx": [
        ("vqc-amp",             "Q2_vqc_amp"),
        ("vqc-claqs",           "Q3_vqc_claqs"),
        ("vqc-claqs-classical", "C1_classical_control"),
    ],
}

CSV_COLUMNS = [
    "encoder", "d_enc", "group", "model", "n_qubits", "seed",
    "eff_proj_dim", "n_chunks", "q_depth",
    "val_auprc", "val_f1", "val_precision", "val_recall",
    "val_ece", "val_brier", "threshold",
    "best_epoch", "n_params", "time_seconds", "ckpt", "git_sha", "timestamp",
]


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _opt_round(val, n: int = 6):
    if val is None or val == "":
        return ""
    try:
        return round(float(val), n)
    except (TypeError, ValueError):
        return val


def _train_args(d_enc: int, n_qubits: int) -> argparse.Namespace:
    return argparse.Namespace(
        bert_dim=d_enc,
        dataset_config="toxicchat0124",
        epochs=12,
        batch_size=16,
        lr=1e-3,
        max_turns=1,
        max_tokens=512,
        proj_dim=2 ** n_qubits,   # informational; model derives eff_proj_dim itself
        hidden_dim=8,
        n_qubits=n_qubits,
        q_layers=8,
        q_depth=8,
        focal_gamma=2.0,
        fbeta=0.5,
        limit=1024,
        seeds=1,
        embed_cache_dir=str(CACHE_DIR),
        out_dir=str(CKPT_DIR),
        n_uploads=4,
        n_measure=2,
        n_chunks=1,
        noise_type="none",
        noise_p=0.0,
        proj_variant="trainable",
        model_type="vqc-claqs",   # overwritten per-cell
        run_all=False, run_amp=False, run_full=False,
    )


def _find_cache(encoder: str, prefix: str) -> Path:
    matches = sorted(glob.glob(str(CACHE_DIR / encoder / f"{prefix}_*.pt")))
    if not matches:
        raise FileNotFoundError(
            f"no cache for encoder={encoder} prefix={prefix} — run build_cache first"
        )
    return Path(matches[-1])


def _ckpt_name(model_type: str, encoder: str, n_qubits: int, seed: int) -> str:
    return f"emb_{model_type}_{encoder}_q{n_qubits}_s{seed}.pt"


def _parent_ckpt(model_type: str, encoder: str, seed: int) -> Path:
    """Path to the §14 baseline checkpoint (n_qubits=8)."""
    return PARENT_CKPT / f"emb_{model_type}_mm_{encoder}_s{seed}.pt"


def _row(*, encoder, d_enc, group, model_type, n_qubits, seed,
         args, result=None, ckpt=None, ckpt_path, elapsed="", sha=""):
    eff_proj_dim = 2 ** n_qubits
    if result is not None:
        vals = dict(
            auprc=result.best_auprc, f1=result.f1,
            prec=result.precision, rec=result.recall,
            ece=result.ece, brier=result.brier,
            thr=result.threshold, best_epoch=result.best_epoch,
            n_params=result.n_params,
        )
    else:
        vals = dict(
            auprc=ckpt.get("best_auprc"), f1=ckpt.get("val_f1"),
            prec=ckpt.get("val_precision"), rec=ckpt.get("val_recall"),
            ece=ckpt.get("val_ece"), brier=ckpt.get("val_brier"),
            thr=ckpt.get("val_threshold"), best_epoch=ckpt.get("best_epoch", ""),
            n_params="",
        )
    return {
        "encoder": encoder, "d_enc": d_enc,
        "group": group, "model": model_type,
        "n_qubits": n_qubits, "seed": seed,
        "eff_proj_dim": eff_proj_dim,
        "n_chunks": args.n_chunks, "q_depth": args.q_depth,
        "val_auprc":     _opt_round(vals["auprc"]),
        "val_f1":        _opt_round(vals["f1"]),
        "val_precision": _opt_round(vals["prec"]),
        "val_recall":    _opt_round(vals["rec"]),
        "val_ece":       _opt_round(vals["ece"]),
        "val_brier":     _opt_round(vals["brier"]),
        "threshold":     _opt_round(vals["thr"]),
        "best_epoch":    vals["best_epoch"] if vals["best_epoch"] is not None else "",
        "n_params":      vals["n_params"],
        "time_seconds":  elapsed,
        "ckpt":          ckpt_path.name,
        "git_sha":       sha,
        "timestamp":     dt.datetime.now().isoformat(timespec="seconds"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Qubit sweep training.")
    ap.add_argument("--qubits", nargs="+", type=int,
                    default=QUBIT_SWEEP,
                    help="Qubit counts to train (default: 5 6 7 8).")
    ap.add_argument("--encoders", nargs="+",
                    default=list(ENCODER_HEADS),
                    choices=list(ENCODER_HEADS),
                    help="Encoders to train (default: all three).")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--force-retrain", action="store_true")
    cli = ap.parse_args()

    device = torch.device("cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sha = _git_sha()

    new_file = not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0
    fh = CSV_PATH.open("a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
    if new_file:
        w.writeheader()

    print(f"[qubits_sweep/train] qubits={cli.qubits}  encoders={cli.encoders}  seeds={cli.seeds}")

    t_global = time.time()
    try:
        for n_qubits in sorted(cli.qubits):
            for enc_name in cli.encoders:
                if enc_name not in ENCODER_HEADS:
                    print(f"[qubits_sweep/train] !! unknown encoder {enc_name}, skipping")
                    continue
                d_enc = ENCODERS[enc_name].d_enc
                args = _train_args(d_enc, n_qubits)

                try:
                    train_cache = _find_cache(enc_name, "train")
                    val_cache   = _find_cache(enc_name, "val")
                except FileNotFoundError as e:
                    print(f"[qubits_sweep/train] !! skipping {enc_name}: {e}")
                    continue

                train_ds = EmbeddingDataset(train_cache)
                val_ds   = EmbeddingDataset(val_cache)
                print(f"\n[qubits_sweep/train] === q{n_qubits}/{enc_name} "
                      f"eff_proj_dim={2**n_qubits} "
                      f"train N={len(train_ds)} val N={len(val_ds)} ===")

                for model_type, group in ENCODER_HEADS[enc_name]:
                    for seed in range(cli.seeds):

                        if n_qubits == 8:
                            # Reuse the existing §14 checkpoint — no retraining.
                            ckpt_path = _parent_ckpt(model_type, enc_name, seed)
                            if ckpt_path.exists():
                                ckpt = torch.load(ckpt_path, map_location="cpu",
                                                  weights_only=False)
                                w.writerow(_row(
                                    encoder=enc_name, d_enc=d_enc, group=group,
                                    model_type=model_type, n_qubits=8, seed=seed,
                                    args=args, ckpt=ckpt, ckpt_path=ckpt_path, sha=sha,
                                ))
                                fh.flush()
                                print(f"[qubits_sweep/train] REUSE §14 {ckpt_path.name}")
                            else:
                                print(f"[qubits_sweep/train] !! §14 ckpt not found: {ckpt_path}")
                            continue

                        ckpt_path = CKPT_DIR / _ckpt_name(model_type, enc_name, n_qubits, seed)
                        if ckpt_path.exists() and not cli.force_retrain:
                            ckpt = torch.load(ckpt_path, map_location="cpu",
                                              weights_only=False)
                            w.writerow(_row(
                                encoder=enc_name, d_enc=d_enc, group=group,
                                model_type=model_type, n_qubits=n_qubits, seed=seed,
                                args=args, ckpt=ckpt, ckpt_path=ckpt_path, sha=sha,
                            ))
                            fh.flush()
                            print(f"[qubits_sweep/train] SKIP {ckpt_path.name} (exists)")
                            continue

                        args.model_type = model_type
                        args.ckpt_tag   = f"{enc_name}_q{n_qubits}"
                        print(f"\n[qubits_sweep/train] ===== TRAIN  q{n_qubits}  "
                              f"{enc_name}  {model_type}  seed={seed} "
                              f"eff_proj={2**n_qubits} -> {ckpt_path.name} =====")
                        t0 = time.time()
                        r = train_one(args, model_type, train_ds, val_ds, device, seed)
                        elapsed = round(time.time() - t0, 2)

                        # train_one saves under its own naming; rename to canonical path.
                        interim = CKPT_DIR / f"emb_{model_type}_{enc_name}_q{n_qubits}_s{seed}.pt"
                        if interim != ckpt_path and interim.exists():
                            interim.rename(ckpt_path)

                        w.writerow(_row(
                            encoder=enc_name, d_enc=d_enc, group=group,
                            model_type=model_type, n_qubits=n_qubits, seed=seed,
                            args=args, result=r, elapsed=elapsed,
                            ckpt_path=ckpt_path, sha=sha,
                        ))
                        fh.flush()
                        print(f"[qubits_sweep/train] DONE  q{n_qubits}/{enc_name}/{model_type} "
                              f"s{seed}  auprc={r.best_auprc:.4f}  "
                              f"params={r.n_params:,}  "
                              f"elapsed={elapsed/60:.2f} min")
    finally:
        fh.close()

    print(f"\n[qubits_sweep/train] all cells processed in "
          f"{(time.time()-t_global)/60:.2f} min")
    print(f"[qubits_sweep/train] CSV -> {CSV_PATH}")


if __name__ == "__main__":
    main()
