from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import subprocess
import time
from pathlib import Path

import torch

from src.embed import EmbeddingDataset
from src.train_emb import train_one

ROOT = Path("experiments_truncation/trunc_1")
CACHE_DIR = ROOT / "cache"
MAN_DIR = ROOT / "manifest"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
CSV_PATH = RESULTS_DIR / "trunc_1_train.csv"

MODEL_SPECS = [
    ("vqc-claqs", "vqc_noiseless"),
    ("vqc-claqs-classical", "classical_control"),
]
CKPT_TAG = "trunc1"
EXPERIMENT = "trunc_1"

CSV_COLUMNS = [
    "experiment", "group", "model", "seed",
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


def _train_args(epochs: int, max_tokens: int) -> argparse.Namespace:
    return argparse.Namespace(
        encoder="distilbert-base-uncased",
        dataset_config="toxicchat0124",
        epochs=epochs,
        batch_size=16,
        lr=1e-3,
        max_turns=1,
        max_tokens=max_tokens,
        proj_dim=32,            # overridden by eff_proj_dim for claqs models
        hidden_dim=8,
        n_qubits=8,
        q_layers=2,
        q_depth=3,
        focal_gamma=2.0,
        fbeta=0.5,
        limit=1024,
        seeds=1,
        embed_cache_dir=str(CACHE_DIR),
        out_dir=str(CKPT_DIR),
        n_uploads=4,
        n_measure=2,
        n_chunks=4,
        noise_type="none",
        noise_p=0.0,
        ckpt_tag=CKPT_TAG,
        model_type="vqc-claqs",      # overwritten per-model below
        run_all=False, run_amp=False, run_full=False,
    )


def _find_cache(prefix: str) -> Path:
    matches = sorted(glob.glob(str(CACHE_DIR / f"{prefix}_*.pt")))
    assert matches, f"no cache found for prefix={prefix} -- run build_cache first"
    return Path(matches[-1])


def _row(*, group, seed, ckpt_path, args, ckpt=None, result=None,
         elapsed="", n_params="", sha=""):
    if result is not None:
        vals = dict(
            auprc=result.best_auprc, precision=result.precision,
            recall=result.recall, f1=result.f1, ece=result.ece,
            brier=result.brier, threshold=result.threshold,
            best_epoch=result.best_epoch,
            tlf=result.train_loss_final, ttpe=result.train_time_per_epoch,
            n_params=result.n_params,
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
            n_params=n_params,
        )
    return {
        "experiment": EXPERIMENT,
        "group": group,
        "model": ckpt_path.stem.split("_")[1] if ckpt is None else ckpt.get("model_type", ""),
        "seed": seed,
        "n_qubits": args.n_qubits, "n_chunks": args.n_chunks,
        "q_depth": args.q_depth, "max_tokens": args.max_tokens,
        "noise_p": args.noise_p,
        "val_auprc": _opt_round(vals["auprc"]),
        "val_precision": _opt_round(vals["precision"]),
        "val_recall": _opt_round(vals["recall"]),
        "val_f1": _opt_round(vals["f1"]),
        "val_ece": _opt_round(vals["ece"]),
        "val_brier": _opt_round(vals["brier"]),
        "threshold": _opt_round(vals["threshold"]),
        "best_epoch": vals["best_epoch"] if vals["best_epoch"] is not None else "",
        "train_loss_final": _opt_round(vals["tlf"]),
        "train_time_per_epoch": _opt_round(vals["ttpe"], 2),
        "n_params": vals["n_params"],
        "time_seconds": elapsed,
        "ckpt": ckpt_path.name,
        "git_sha": sha,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="trunc_1 matched-control trainer.")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--force-retrain", action="store_true")
    cli = ap.parse_args()

    # Pull max_tokens from the manifest written by build_cache -- guarantees the
    # trainer matches whatever the cache was built at (single source of truth).
    man = json.loads((MAN_DIR / "indices.json").read_text(encoding="utf-8"))
    max_tokens = int(man["max_tokens"])
    args = _train_args(cli.epochs, max_tokens)

    train_cache = _find_cache("train_inbudget")
    val_cache = _find_cache("val_inbudget")
    train_ds = EmbeddingDataset(train_cache)
    val_ds = EmbeddingDataset(val_cache)
    n_pos = sum(train_ds.get_labels())
    print(f"[trunc_1] device=cpu  max_tokens={max_tokens}  seeds={cli.seeds}  epochs={cli.epochs}")
    print(f"[trunc_1] train cache: {train_cache.name}  N={len(train_ds)} "
          f"(pos={n_pos}, neg={len(train_ds)-n_pos})")
    print(f"[trunc_1] val   cache: {val_cache.name}    N={len(val_ds)}")

    device = torch.device("cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sha = _git_sha()
    new_file = not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0
    fh = CSV_PATH.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
    if new_file:
        writer.writeheader()

    t0_global = time.time()
    try:
        for model_type, group in MODEL_SPECS:
            args.model_type = model_type
            for seed in range(cli.seeds):
                ckpt_path = CKPT_DIR / f"emb_{model_type}_{CKPT_TAG}_s{seed}.pt"
                if ckpt_path.exists() and not cli.force_retrain:
                    print(f"[trunc_1] SKIP {ckpt_path.name} (exists)")
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                    writer.writerow(_row(group=group, seed=seed, ckpt_path=ckpt_path,
                                         args=args, ckpt=ckpt, sha=sha))
                    fh.flush()
                    continue
                print(f"\n[trunc_1] ===== TRAIN  {model_type}  seed={seed} -> {ckpt_path.name} =====")
                t0 = time.time()
                r = train_one(args, model_type, train_ds, val_ds, device, seed)
                elapsed = round(time.time() - t0, 2)
                writer.writerow(_row(group=group, seed=seed, ckpt_path=ckpt_path,
                                     args=args, result=r, elapsed=elapsed, sha=sha))
                fh.flush()
                print(f"[trunc_1] DONE  {model_type} s{seed}  auprc={r.best_auprc:.4f}  "
                      f"params={r.n_params:,}  elapsed={elapsed/60:.2f} min")
    finally:
        fh.close()

    print(f"\n[trunc_1] all runs processed in {(time.time()-t0_global)/60:.2f} min")
    print(f"[trunc_1] CSV -> {CSV_PATH}")


if __name__ == "__main__":
    main()
