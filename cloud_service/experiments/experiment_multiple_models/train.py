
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

ROOT = Path("experiment_multiple_models")
CACHE_DIR = ROOT / "cache"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
CSV_PATH = RESULTS_DIR / "multiple_models_train.csv"

# (model_type, group_label). Q* = quantum, C* = matched-control classical,
# B* = standalone classical baselines. See README §3.1.
MODEL_SPECS: list[tuple[str, str]] = [
    ("qnn",                  "Q1_qnn"),
    ("vqc-amp",              "Q2_vqc_amp"),
    ("vqc-claqs",            "Q3_vqc_claqs"),
    ("vqc",                  "Q4_vqc_angle"),
    ("qlstm-amp",            "Q5_qlstm_amp"),
    ("vqc-claqs-classical",  "C1_classical_control"),
    ("mlp",                  "B1_mlp"),
    ("linear",               "B2_linear"),
]

CKPT_TAG = "mm"  # = "multiple_models"

CSV_COLUMNS = [
    "encoder", "d_enc", "group", "model", "seed",
    "n_qubits", "n_chunks", "q_depth", "max_tokens", "noise_p",
    "val_auprc", "val_precision", "val_recall", "val_f1",
    "val_ece", "val_brier", "threshold",
    "best_epoch", "train_loss_final", "train_time_per_epoch",
    "n_params", "time_seconds", "ckpt", "git_sha", "timestamp",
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


def _train_args(d_enc: int, epochs: int) -> argparse.Namespace:
    """Identical hyperparameters across (encoder, head, seed) — only d_enc / model_type change."""
    return argparse.Namespace(
        bert_dim=d_enc,            # picked up by the patched train_one
        encoder="(set per cell)",   # informational only
        dataset_config="toxicchat0124",
        epochs=epochs,
        batch_size=16,
        lr=1e-3,
        max_turns=1,
        max_tokens=512,
        proj_dim=256,              # eff_proj_dim for non-amp heads matches amp heads
        hidden_dim=8,
        n_qubits=8,
        q_layers=8,                # for qlstm-amp (the q_depth analog)
        q_depth=8,                 # for vqc-*, qnn
        focal_gamma=2.0,
        fbeta=0.5,
        limit=1024,                # informational; not used since we pass datasets
        seeds=1,                   # outer loop handles seeds; train_one trains 1
        embed_cache_dir=str(CACHE_DIR),
        out_dir=str(CKPT_DIR),
        n_uploads=4,
        n_measure=2,
        n_chunks=1,                # single-chunk amplitude — key design choice
        noise_type="none",
        noise_p=0.0,
        ckpt_tag=CKPT_TAG,
        model_type="vqc-claqs",    # overwritten per-cell below
        run_all=False, run_amp=False, run_full=False,
    )


def _find_cache(encoder: str, prefix: str) -> Path:
    matches = sorted(glob.glob(str(CACHE_DIR / encoder / f"{prefix}_*.pt")))
    if not matches:
        raise FileNotFoundError(
            f"no cache for encoder={encoder} prefix={prefix} -- run build_cache first"
        )
    return Path(matches[-1])


def _row(*, encoder, d_enc, group, model_type, seed, args,
         result=None, ckpt=None, ckpt_path, elapsed="", sha=""):
    if result is not None:
        v = dict(auprc=result.best_auprc, precision=result.precision,
                 recall=result.recall, f1=result.f1, ece=result.ece,
                 brier=result.brier, threshold=result.threshold,
                 best_epoch=result.best_epoch,
                 tlf=result.train_loss_final, ttpe=result.train_time_per_epoch,
                 n_params=result.n_params)
    else:
        v = dict(auprc=ckpt.get("best_auprc"), precision=ckpt.get("val_precision"),
                 recall=ckpt.get("val_recall"), f1=ckpt.get("val_f1"),
                 ece=ckpt.get("val_ece"), brier=ckpt.get("val_brier"),
                 threshold=ckpt.get("val_threshold"),
                 best_epoch=ckpt.get("best_epoch", ""),
                 tlf=ckpt.get("train_loss_final"),
                 ttpe=ckpt.get("train_time_per_epoch"),
                 n_params="")
    return {
        "encoder": encoder, "d_enc": d_enc, "group": group, "model": model_type,
        "seed": seed,
        "n_qubits": args.n_qubits, "n_chunks": args.n_chunks,
        "q_depth": args.q_depth, "max_tokens": args.max_tokens,
        "noise_p": args.noise_p,
        "val_auprc": _opt_round(v["auprc"]),
        "val_precision": _opt_round(v["precision"]),
        "val_recall": _opt_round(v["recall"]),
        "val_f1": _opt_round(v["f1"]),
        "val_ece": _opt_round(v["ece"]),
        "val_brier": _opt_round(v["brier"]),
        "threshold": _opt_round(v["threshold"]),
        "best_epoch": v["best_epoch"] if v["best_epoch"] is not None else "",
        "train_loss_final": _opt_round(v["tlf"]),
        "train_time_per_epoch": _opt_round(v["ttpe"], 2),
        "n_params": v["n_params"],
        "time_seconds": elapsed,
        "ckpt": ckpt_path.name,
        "git_sha": sha,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
    }


def _ckpt_name(model_type: str, encoder: str, seed: int) -> str:
    return f"emb_{model_type}_{CKPT_TAG}_{encoder}_s{seed}.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 5 encoders × 8 heads × 5 seeds.")
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS),
                    help="Subset of encoders to train (default: all 5).")
    ap.add_argument("--heads", nargs="+", default=[m for m, _ in MODEL_SPECS],
                    help="Subset of heads to train (default: all 8).")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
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

    head_specs = [(m, g) for m, g in MODEL_SPECS if m in cli.heads]
    encoders = [e for e in cli.encoders if e in ENCODERS]
    print(f"[mm/train] encoders={encoders}  heads={[m for m,_ in head_specs]}  "
          f"seeds={cli.seeds}  epochs={cli.epochs}")

    t_global = time.time()
    try:
        for enc_name in encoders:
            d_enc = ENCODERS[enc_name].d_enc
            args = _train_args(d_enc, cli.epochs)
            try:
                train_cache = _find_cache(enc_name, "train")
                val_cache = _find_cache(enc_name, "val")
            except FileNotFoundError as e:
                print(f"[mm/train] !! skipping encoder={enc_name}: {e}")
                continue
            train_ds = EmbeddingDataset(train_cache)
            val_ds = EmbeddingDataset(val_cache)
            n_pos = sum(train_ds.get_labels())
            print(f"\n[mm/train] === encoder={enc_name} d_enc={d_enc} === "
                  f"train N={len(train_ds)} (pos={n_pos}) val N={len(val_ds)}")

            for model_type, group in head_specs:
                args.model_type = model_type
                for seed in range(cli.seeds):
                    ckpt_path = CKPT_DIR / _ckpt_name(model_type, enc_name, seed)
                    if ckpt_path.exists() and not cli.force_retrain:
                        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                        w.writerow(_row(encoder=enc_name, d_enc=d_enc, group=group,
                                        model_type=model_type, seed=seed, args=args,
                                        ckpt=ckpt, ckpt_path=ckpt_path, sha=sha))
                        fh.flush()
                        print(f"[mm/train] SKIP {ckpt_path.name} (exists)")
                        continue

                    # The shared train_one writes to args.out_dir with a fixed
                    # naming pattern `emb_{model_type}_{ckpt_tag}_s{seed}.pt`;
                    # we override the ckpt_tag per-cell to encode the encoder
                    # too, then rename to our canonical scheme.
                    args.ckpt_tag = f"{CKPT_TAG}_{enc_name}"
                    print(f"\n[mm/train] ===== TRAIN  {enc_name}  {model_type}  seed={seed} -> {ckpt_path.name} =====")
                    t0 = time.time()
                    r = train_one(args, model_type, train_ds, val_ds, device, seed)
                    elapsed = round(time.time() - t0, 2)
                    # train_one saved as `emb_{model_type}_{mm_encoder}_s{seed}.pt`,
                    # which matches our canonical _ckpt_name exactly — no rename needed.
                    w.writerow(_row(encoder=enc_name, d_enc=d_enc, group=group,
                                    model_type=model_type, seed=seed, args=args,
                                    result=r, elapsed=elapsed, ckpt_path=ckpt_path,
                                    sha=sha))
                    fh.flush()
                    print(f"[mm/train] DONE  {enc_name} {model_type} s{seed}  "
                          f"auprc={r.best_auprc:.4f}  params={r.n_params:,}  "
                          f"elapsed={elapsed/60:.2f} min")
    finally:
        fh.close()

    print(f"\n[mm/train] all cells processed in {(time.time()-t_global)/60:.2f} min")
    print(f"[mm/train] CSV -> {CSV_PATH}")


if __name__ == "__main__":
    main()
