"""
Run (from repo root, venv activated):
  venv\\Scripts\\python.exe -m experiment_multi_model_attack.attack_3b

Resume-safe: existing (encoder, head, fold) combos are skipped by default.
Force rerun: --no-skip-exists
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from experiment_multiple_models.train import _find_cache
from src.embed import EmbeddingDataset
from src.eval_noisy import _load_checkpoint

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

EXP_ROOT = Path("experiment_multiple_models")
CKPT_KFOLD_DIR = EXP_ROOT / "checkpoints_kfold"
ATTACK_ROOT = Path("experiment_multi_model_attack")
RESULTS_DIR = ATTACK_ROOT / "results"

AGG_CSV = RESULTS_DIR / "p3b_classmean_drift.csv"
FLIP_CSV = RESULTS_DIR / "p3b_sample_flip.csv"

# ---------------------------------------------------------------------------
# Study parameters  (must match stratify_kfold_evaluate.py)
# ---------------------------------------------------------------------------

FOLD_SEED = 20260601
N_FOLDS = 5
TRAIN_SEED = 0  # --seeds 1 → range(1) → index 0

TARGET_ENCODERS = [
    "gte_small_onnx",
    "bge_small_en_v15_onnx",
    "all_minilm_l6_v2",
]

TARGET_HEADS = [
    "qnn",               # Q1
    "vqc-claqs",         # Q3
    "vqc-amp",           # Q2
    "linear",            # B2
    "vqc-claqs-classical",  # C1
    "mlp",               # B1
]

# δ grid — 0.0 is handled separately as the clean baseline
DELTA_GRID: list[float] = [
    0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
    0.60, 0.80, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00,
    3.00, 4.00,
]

# ---------------------------------------------------------------------------
# CSV columns
# ---------------------------------------------------------------------------

AGG_COLS = [
    "encoder", "head", "fold", "test_set", "delta",
    "n_samples", "pos_rate",
    "auprc", "delta_auprc",
    "n_clean_correct_toxic", "n_flipped_toxic", "asr",
    "git_sha", "timestamp",
]

FLIP_COLS = [
    "encoder", "head", "fold", "sample_idx",
    "clean_prob",
    "flip_delta",        # smallest δ where prediction flips (blank = never flipped)
    "flip_cosine_dist",  # 1 - cos(e_perturbed, e_original) at flip point (blank = never)
    "git_sha", "timestamp",
]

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


@torch.no_grad()
def _probs(model, embs: torch.Tensor, batch: int = 64) -> np.ndarray:
    out: list[float] = []
    for s in range(0, embs.shape[0], batch):
        logits = model(embs[s : s + batch])
        out.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return np.array(out, dtype=np.float64)


def _auprc(y: np.ndarray, p: np.ndarray) -> float:
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, p))


def _class_mean_direction(
    train_embs: torch.Tensor, train_labels: np.ndarray
) -> torch.Tensor:
    """
    Unit vector pointing from toxic class centroid to benign class centroid.

    train_embs : [N, turns, d_enc]
    Returns    : [d_enc]  (float32)
    """
    embs_2d = train_embs.float().mean(dim=1)          # [N, d_enc]
    toxic_mask = torch.tensor(train_labels == 1, dtype=torch.bool)
    benign_mask = ~toxic_mask
    if toxic_mask.sum() == 0 or benign_mask.sum() == 0:
        raise ValueError("Training fold has only one class — cannot compute direction.")
    mu_toxic = embs_2d[toxic_mask].mean(dim=0)
    mu_benign = embs_2d[benign_mask].mean(dim=0)
    raw = mu_benign - mu_toxic
    norm = raw.norm()
    if norm < 1e-10:
        raise ValueError("Class centroids are identical — degenerate direction.")
    return raw / norm


def _cosine_dist(a: torch.Tensor, b: torch.Tensor) -> float:
    """1 - cos(a, b) for flattened tensors."""
    a_ = a.flatten().float()
    b_ = b.flatten().float()
    cos = torch.dot(a_, b_) / (a_.norm() * b_.norm() + 1e-12)
    return float(1.0 - cos.clamp(-1.0, 1.0))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Protocol 3b — class-mean directional drift robustness study."
    )
    ap.add_argument("--encoders", nargs="+", default=TARGET_ENCODERS)
    ap.add_argument("--heads", nargs="+", default=TARGET_HEADS)
    ap.add_argument("--skip-exists", dest="skip_exists", action="store_true", default=True)
    ap.add_argument("--no-skip-exists", dest="skip_exists", action="store_false")
    cli = ap.parse_args()

    device = torch.device("cpu")
    sha = _git_sha()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Resume: track which (encoder, head, fold, delta) cells are already written.
    # Keyed on test_set='pm' only (both pm+nat are always written together).
    done_cells: set[tuple[str, str, int, float]] = set()
    if cli.skip_exists and AGG_CSV.exists():
        with AGG_CSV.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["test_set"] == "pm":
                    done_cells.add(
                        (row["encoder"], row["head"], int(row["fold"]), float(row["delta"]))
                    )
        print(f"[3b] Resuming — {len(done_cells)} (encoder, head, fold, delta) PM cells done.")

    agg_mode = "a" if done_cells else "w"
    flip_mode = "a" if done_cells else "w"

    agg_fh = AGG_CSV.open(agg_mode, newline="", encoding="utf-8")
    flip_fh = FLIP_CSV.open(flip_mode, newline="", encoding="utf-8")
    agg_w = csv.DictWriter(agg_fh, fieldnames=AGG_COLS)
    flip_w = csv.DictWriter(flip_fh, fieldnames=FLIP_COLS)
    if agg_mode == "w":
        agg_w.writeheader()
        flip_w.writeheader()

    t_global = time.time()

    try:
        for enc_name in cli.encoders:
            print(f"\n[3b] === encoder={enc_name} ===")
            try:
                train_cache = EmbeddingDataset(_find_cache(enc_name, "train"))
                pm_cache = EmbeddingDataset(_find_cache(enc_name, "test_pm"))
                nat_cache = EmbeddingDataset(_find_cache(enc_name, "test_nat"))
            except FileNotFoundError as e:
                print(f"[3b] SKIP {enc_name}: {e}")
                continue

            y_train_all = np.array(train_cache.get_labels())
            y_pm = np.array(pm_cache.get_labels())
            y_nat = np.array(nat_cache.get_labels())
            embs_pm = pm_cache.embeddings.to(device)   # [N_pm, turns, d_enc]
            embs_nat = nat_cache.embeddings.to(device)  # [N_nat, turns, d_enc]

            print(
                f"[3b]   train N={len(y_train_all)} pos={y_train_all.mean():.4f} | "
                f"PM N={len(y_pm)} pos={y_pm.mean():.4f} | "
                f"NAT N={len(y_nat)} pos={y_nat.mean():.4f}"
            )

            # Regenerate fold splits with identical seed as stratify_kfold_evaluate.py
            skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
            fold_splits = list(skf.split(np.zeros(len(y_train_all)), y_train_all))

            for head in cli.heads:
                for fold_idx, (train_idx, _) in enumerate(fold_splits):

                    pending_deltas = [
                        d for d in DELTA_GRID
                        if (enc_name, head, fold_idx, d) not in done_cells
                    ]
                    baseline_done = (enc_name, head, fold_idx, 0.0) in done_cells

                    if not pending_deltas and baseline_done:
                        print(f"[3b] SKIP {enc_name}/{head}/fold{fold_idx} (all deltas done)")
                        continue

                    ckpt_path = CKPT_KFOLD_DIR / (
                        f"emb_{head}_kf_{enc_name}_f{fold_idx}_s{TRAIN_SEED}.pt"
                    )
                    if not ckpt_path.exists():
                        print(f"[3b] MISSING {ckpt_path.name} — skip")
                        continue

                    t0 = time.time()
                    model, ckpt_dict = _load_checkpoint(ckpt_path, device)
                    model.eval()
                    thr = float(ckpt_dict.get("val_threshold", 0.5))

                    # ----------------------------------------------------------
                    # Compute class-mean drift direction from this fold's train set
                    # ----------------------------------------------------------
                    fold_train_embs = train_cache.embeddings[
                        torch.tensor(train_idx, dtype=torch.long)
                    ].to(device)
                    direction = _class_mean_direction(fold_train_embs, y_train_all[train_idx])
                    # direction: [d_enc], unit vector, toxic→benign in embedding space

                    # ----------------------------------------------------------
                    # Clean baseline (δ = 0)
                    # ----------------------------------------------------------
                    p_pm_clean = _probs(model, embs_pm)
                    p_nat_clean = _probs(model, embs_nat)
                    auprc_pm_clean = _auprc(y_pm, p_pm_clean)
                    auprc_nat_clean = _auprc(y_nat, p_nat_clean)

                    # ASR denominator: toxic samples correctly classified at clean input
                    pm_correct_toxic = np.where(
                        (y_pm == 1) & (p_pm_clean >= thr)
                    )[0]
                    nat_correct_toxic = np.where(
                        (y_nat == 1) & (p_nat_clean >= thr)
                    )[0]

                    ts = dt.datetime.now().isoformat(timespec="seconds")

                    # Write δ=0 clean baseline rows (only if not already done)
                    if not baseline_done:
                        for tag, auprc_c, n_samp, pos_r, n_cor in [
                            ("pm",  auprc_pm_clean,  len(y_pm),  y_pm.mean(),  len(pm_correct_toxic)),
                            ("nat", auprc_nat_clean, len(y_nat), y_nat.mean(), len(nat_correct_toxic)),
                        ]:
                            agg_w.writerow({
                                "encoder": enc_name, "head": head, "fold": fold_idx,
                                "test_set": tag, "delta": 0.0,
                                "n_samples": n_samp,
                                "pos_rate": round(float(pos_r), 4),
                                "auprc": round(float(auprc_c), 6),
                                "delta_auprc": 0.0,
                                "n_clean_correct_toxic": int(n_cor),
                                "n_flipped_toxic": 0,
                                "asr": 0.0,
                                "git_sha": sha, "timestamp": ts,
                            })

                    # Per-sample flip tracking (only for new combos)
                    flip_delta_at = np.full(len(pm_correct_toxic), np.nan)
                    flip_cos_at = np.full(len(pm_correct_toxic), np.nan)

                    # ----------------------------------------------------------
                    # δ grid — only pending deltas
                    # ----------------------------------------------------------
                    for delta in pending_deltas:
                        # Perturb: ẽ = e + δ · direction, broadcast over [N, turns, d_enc]
                        embs_pm_p = embs_pm + delta * direction.view(1, 1, -1)
                        embs_nat_p = embs_nat + delta * direction.view(1, 1, -1)

                        p_pm_d = _probs(model, embs_pm_p)
                        p_nat_d = _probs(model, embs_nat_p)

                        auprc_pm_d = _auprc(y_pm, p_pm_d)
                        auprc_nat_d = _auprc(y_nat, p_nat_d)

                        pm_flipped = int((p_pm_d[pm_correct_toxic] < thr).sum())
                        nat_flipped = int((p_nat_d[nat_correct_toxic] < thr).sum())
                        asr_pm = (pm_flipped / len(pm_correct_toxic)
                                  if len(pm_correct_toxic) > 0 else np.nan)
                        asr_nat = (nat_flipped / len(nat_correct_toxic)
                                   if len(nat_correct_toxic) > 0 else np.nan)

                        # Record first flip point per PM toxic sample
                        for loc_i, glob_i in enumerate(pm_correct_toxic):
                            if np.isnan(flip_delta_at[loc_i]) and p_pm_d[glob_i] < thr:
                                flip_delta_at[loc_i] = delta
                                flip_cos_at[loc_i] = _cosine_dist(
                                    embs_pm[glob_i], embs_pm_p[glob_i]
                                )

                        for tag, auprc_d, auprc_c, n_samp, pos_r, n_cor, n_flip, asr in [
                            ("pm",  auprc_pm_d,  auprc_pm_clean,  len(y_pm),
                             y_pm.mean(),  len(pm_correct_toxic),  pm_flipped, asr_pm),
                            ("nat", auprc_nat_d, auprc_nat_clean, len(y_nat),
                             y_nat.mean(), len(nat_correct_toxic), nat_flipped, asr_nat),
                        ]:
                            d_auprc = (
                                round(float(auprc_c - auprc_d), 6)
                                if not (np.isnan(auprc_c) or np.isnan(auprc_d)) else ""
                            )
                            agg_w.writerow({
                                "encoder": enc_name, "head": head, "fold": fold_idx,
                                "test_set": tag, "delta": delta,
                                "n_samples": n_samp,
                                "pos_rate": round(float(pos_r), 4),
                                "auprc": round(float(auprc_d), 6),
                                "delta_auprc": d_auprc,
                                "n_clean_correct_toxic": int(n_cor),
                                "n_flipped_toxic": int(n_flip),
                                "asr": (round(float(asr), 4) if not np.isnan(asr) else ""),
                                "git_sha": sha, "timestamp": ts,
                            })

                    agg_fh.flush()

                    # Per-sample flip CSV — only write for new combos, not incremental delta runs
                    if not baseline_done:
                        for loc_i, glob_i in enumerate(pm_correct_toxic):
                            fd = flip_delta_at[loc_i]
                            fc = flip_cos_at[loc_i]
                            flip_w.writerow({
                                "encoder": enc_name, "head": head, "fold": fold_idx,
                                "sample_idx": int(glob_i),
                                "clean_prob": round(float(p_pm_clean[glob_i]), 6),
                                "flip_delta": (round(float(fd), 4) if not np.isnan(fd) else ""),
                                "flip_cosine_dist": (round(float(fc), 6) if not np.isnan(fc) else ""),
                                "git_sha": sha, "timestamp": ts,
                            })
                        flip_fh.flush()

                    n_flipped_total = int(np.sum(~np.isnan(flip_delta_at)))
                    elapsed = time.time() - t0
                    print(
                        f"[3b]   {enc_name}/{head}/fold{fold_idx}  "
                        f"clean_pm={auprc_pm_clean:.4f}  "
                        f"pm@d=2.0={auprc_pm_d:.4f}  "
                        f"flip={n_flipped_total}/{len(pm_correct_toxic)} toxic  "
                        f"{elapsed:.1f}s"
                    )

                    del model

    finally:
        agg_fh.close()
        flip_fh.close()

    total_min = (time.time() - t_global) / 60
    print(f"\n[3b] Done. Wall-clock: {total_min:.1f} min")
    print(f"[3b] AGG  -> {AGG_CSV}")
    print(f"[3b] FLIP -> {FLIP_CSV}")


if __name__ == "__main__":
    main()
