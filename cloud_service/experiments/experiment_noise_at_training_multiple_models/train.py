
from __future__ import annotations

import argparse
import csv
import datetime as dt
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

from experiment_multiple_models.onnx_encoders import ENCODERS
from experiment_multiple_models.train import _find_cache, _train_args
from src.embed import EmbeddingDataset
from src.train_emb import train_one

ROOT = Path("experiment_noise_at_training_multiple_models")
CACHE_DIR = Path("experiment_multiple_models") / "cache"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
CSV_PATH = RESULTS_DIR / "noise_sweep_train.csv"

CKPT_TAG = "ns"

NOISE_HEAD_SPECS: list[tuple[str, str]] = [
    ("qnn",                 "Q1_qnn"),
    ("vqc-amp",             "Q2_vqc_amp"),
    ("vqc-claqs",           "Q3_vqc_claqs"),
    ("vqc-claqs-classical", "C1_classical_control"),
    ("mlp",                 "B1_mlp"),
    ("linear",              "B2_linear"),
]

CSV_COLUMNS = [
    "encoder", "d_enc", "group", "model", "noise_type", "noise_p",
    "fold", "n_folds", "seed",
    "n_qubits", "n_chunks", "q_depth",
    "val_auprc", "val_f1", "val_precision", "val_recall",
    "val_ece", "val_brier", "threshold",
    "best_epoch", "train_loss_final", "train_time_per_epoch",
    "n_params", "time_seconds", "ckpt", "git_sha", "timestamp",
]

FOLD_SEED = 42


# ---------------------------------------------------------------------------
# FoldSubset — mirrors stratify_kfold_evaluate.FoldSubset
# ---------------------------------------------------------------------------

class FoldSubset(Dataset):
    """Slice of EmbeddingDataset by integer indices; exposes get_labels() for train_one."""

    def __init__(self, base: EmbeddingDataset, indices: np.ndarray) -> None:
        idx = torch.tensor(indices, dtype=torch.long)
        self.embeddings: torch.Tensor = base.embeddings[idx]
        self.labels: torch.Tensor     = base.labels[idx]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"embedding": self.embeddings[i], "label": self.labels[i]}

    def get_labels(self) -> list[int]:
        return self.labels.tolist()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _noise_tag(noise_p: float) -> str:
    """Filename-safe noise tag: 0.0→'p0000', 0.01→'p0100', 0.002→'p0020'."""
    return f"p{int(round(noise_p * 10000)):04d}"


def _ckpt_name(model_type: str, encoder: str, noise_p: float, fold: int, seed: int) -> str:
    return f"emb_{model_type}_{CKPT_TAG}_{encoder}_{_noise_tag(noise_p)}_f{fold}_s{seed}.pt"


def _row_from_result(*, encoder, d_enc, group, model_type, noise_type, noise_p,
                     fold, n_folds, seed, args, result, elapsed, ckpt_path, sha) -> dict:
    def r6(v):
        return round(float(v), 6) if v is not None else ""
    return {
        "encoder": encoder, "d_enc": d_enc, "group": group, "model": model_type,
        "noise_type": noise_type, "noise_p": noise_p,
        "fold": fold, "n_folds": n_folds, "seed": seed,
        "n_qubits": args.n_qubits, "n_chunks": args.n_chunks, "q_depth": args.q_depth,
        "val_auprc":             r6(result.best_auprc),
        "val_f1":                r6(result.f1),
        "val_precision":         r6(result.precision),
        "val_recall":            r6(result.recall),
        "val_ece":               r6(result.ece),
        "val_brier":             r6(result.brier),
        "threshold":             r6(result.threshold),
        "best_epoch":            result.best_epoch,
        "train_loss_final":      r6(result.train_loss_final),
        "train_time_per_epoch":  round(result.train_time_per_epoch, 2),
        "n_params":              result.n_params,
        "time_seconds":          elapsed,
        "ckpt":                  ckpt_path.name,
        "git_sha":               sha,
        "timestamp":             dt.datetime.now().isoformat(timespec="seconds"),
    }


def _row_from_ckpt(*, encoder, d_enc, group, model_type, noise_type, noise_p,
                   fold, n_folds, seed, args, ckpt, ckpt_path, sha) -> dict:
    def g(k, default=""):
        return ckpt.get(k, default)
    return {
        "encoder": encoder, "d_enc": d_enc, "group": group, "model": model_type,
        "noise_type": noise_type, "noise_p": noise_p,
        "fold": fold, "n_folds": n_folds, "seed": seed,
        "n_qubits": args.n_qubits, "n_chunks": args.n_chunks, "q_depth": args.q_depth,
        "val_auprc":             g("best_auprc"),
        "val_f1":                g("val_f1"),
        "val_precision":         g("val_precision"),
        "val_recall":            g("val_recall"),
        "val_ece":               g("val_ece"),
        "val_brier":             g("val_brier"),
        "threshold":             g("val_threshold"),
        "best_epoch":            g("best_epoch"),
        "train_loss_final":      g("train_loss_final"),
        "train_time_per_epoch":  g("train_time_per_epoch"),
        "n_params":              "",
        "time_seconds":          "",
        "ckpt":                  ckpt_path.name,
        "git_sha":               sha,
        "timestamp":             dt.datetime.now().isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Noise-at-training KFold sweep.")
    ap.add_argument("--encoders", nargs="+",
                    default=["gte_small_onnx", "bge_small_en_v15_onnx", "e5_small_v2_onnx"])
    ap.add_argument("--heads", nargs="+", default=[m for m, _ in NOISE_HEAD_SPECS])
    ap.add_argument("--noise-levels", nargs="+", type=float,
                    default=[0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ap.add_argument("--noise-type", default="depolarizing",
                    choices=["depolarizing", "bit_flip", "phase_flip", "amplitude_damping"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--force-retrain", action="store_true")
    cli = ap.parse_args()

    device   = torch.device("cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sha = _git_sha()

    new_file = not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0
    fh = CSV_PATH.open("a", newline="", encoding="utf-8")
    w  = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
    if new_file:
        w.writeheader()

    head_specs   = [(m, g) for m, g in NOISE_HEAD_SPECS if m in cli.heads]
    encoders     = [e for e in cli.encoders if e in ENCODERS]
    noise_levels = sorted(set(cli.noise_levels))

    print(
        f"[ns/train] encoders={encoders}\n"
        f"           heads={[m for m,_ in head_specs]}\n"
        f"           noise_type={cli.noise_type}  levels={noise_levels}\n"
        f"           folds={cli.folds}  seeds={cli.seeds}  epochs={cli.epochs}"
    )

    skf = StratifiedKFold(n_splits=cli.folds, shuffle=True, random_state=FOLD_SEED)
    t_global = time.time()

    try:
        for enc_name in encoders:
            d_enc = ENCODERS[enc_name].d_enc
            try:
                train_cache_path = _find_cache(enc_name, "train")
            except FileNotFoundError as e:
                print(f"[ns/train] !! skipping encoder={enc_name}: {e}")
                continue

            train_ds_full = EmbeddingDataset(train_cache_path)
            all_labels    = np.array(train_ds_full.get_labels())
            all_indices   = np.arange(len(train_ds_full))

            print(f"\n[ns/train] === encoder={enc_name} d_enc={d_enc} "
                  f"N={len(train_ds_full)} ===")

            # Pre-compute fold splits (fixed across noise levels)
            fold_splits = list(skf.split(all_indices, all_labels))

            for noise_p in noise_levels:
                noise_type = cli.noise_type if noise_p > 0.0 else "none"
                print(f"\n[ns/train] --- noise_type={noise_type}  noise_p={noise_p} ---")

                for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
                    train_fold = FoldSubset(train_ds_full, train_idx)
                    val_fold   = FoldSubset(train_ds_full, val_idx)

                    for model_type, group in head_specs:
                        for seed in range(cli.seeds):
                            ckpt_path = CKPT_DIR / _ckpt_name(
                                model_type, enc_name, noise_p, fold_idx, seed
                            )

                            if ckpt_path.exists() and not cli.force_retrain:
                                ckpt = torch.load(
                                    ckpt_path, map_location="cpu", weights_only=False
                                )
                                w.writerow(_row_from_ckpt(
                                    encoder=enc_name, d_enc=d_enc, group=group,
                                    model_type=model_type, noise_type=noise_type,
                                    noise_p=noise_p, fold=fold_idx, n_folds=cli.folds,
                                    seed=seed, args=_train_args(d_enc, cli.epochs),
                                    ckpt=ckpt, ckpt_path=ckpt_path, sha=sha,
                                ))
                                fh.flush()
                                print(f"[ns/train] SKIP {ckpt_path.name}")
                                continue

                            args = _train_args(d_enc, cli.epochs)
                            args.model_type = model_type
                            args.noise_type = noise_type
                            args.noise_p    = noise_p
                            args.out_dir    = str(CKPT_DIR)
                            # train_one saves as emb_{model_type}_{tag}_s{seed}.pt
                            args.ckpt_tag   = f"{CKPT_TAG}_{enc_name}_{_noise_tag(noise_p)}_f{fold_idx}"

                            print(
                                f"\n[ns/train] TRAIN  {enc_name}  {model_type}  "
                                f"noise_p={noise_p}  fold={fold_idx}  seed={seed}"
                            )
                            t0 = time.time()
                            r  = train_one(args, model_type, train_fold, val_fold, device, seed)
                            elapsed = round(time.time() - t0, 2)

                            # Rename from train_one's naming to canonical ckpt_name
                            tag_str  = f"{CKPT_TAG}_{enc_name}_{_noise_tag(noise_p)}_f{fold_idx}"
                            written  = CKPT_DIR / f"emb_{model_type}_{tag_str}_s{seed}.pt"
                            if written.exists() and written != ckpt_path:
                                written.rename(ckpt_path)

                            w.writerow(_row_from_result(
                                encoder=enc_name, d_enc=d_enc, group=group,
                                model_type=model_type, noise_type=noise_type,
                                noise_p=noise_p, fold=fold_idx, n_folds=cli.folds,
                                seed=seed, args=args, result=r,
                                elapsed=elapsed, ckpt_path=ckpt_path, sha=sha,
                            ))
                            fh.flush()
                            print(
                                f"[ns/train] DONE  {enc_name} {model_type} "
                                f"noise_p={noise_p} fold={fold_idx} "
                                f"auprc={r.best_auprc:.4f}  "
                                f"elapsed={elapsed/60:.2f} min"
                            )
    finally:
        fh.close()

    total = (time.time() - t_global) / 60
    print(f"\n[ns/train] finished in {total:.2f} min  CSV -> {CSV_PATH}")


if __name__ == "__main__":
    main()
