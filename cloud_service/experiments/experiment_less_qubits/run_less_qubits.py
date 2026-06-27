"""
Smaller-projection / fewer-qubits experiment on ToxicChat.

Configs tested:
  nq8_nc4  n_qubits=8 n_chunks=4  proj 768->1024  787k surrounding params  [original]
  nq8_nc3  n_qubits=8 n_chunks=3  proj 768->768   590k surrounding params
  nq4_nc4  n_qubits=4 n_chunks=4  proj 768->64     49k surrounding params


Run:
  venv\\Scripts\\python.exe -m experiment_less_qubits.run_less_qubits
  venv\\Scripts\\python.exe -m experiment_less_qubits.run_less_qubits --eval-only
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.embed import EmbeddingDataset
from src.metrics import compute_metrics
from src.train_emb import train_one
from src.eval_noisy import _load_checkpoint

# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

@dataclass
class Config:
    name:     str
    n_qubits: int
    n_chunks: int

    @property
    def proj_dim(self) -> int:
        return self.n_chunks * (2 ** self.n_qubits)

    @property
    def proj_params(self) -> int:
        return 768 * self.proj_dim + self.proj_dim

    @property
    def vqc_params(self) -> int:
        return 3 * self.n_qubits * 2   # q_depth=3, 2 rotation types, shared weights


CONFIGS = [
    Config("nq8_nc4", n_qubits=8, n_chunks=4),   # original
    Config("nq8_nc3", n_qubits=8, n_chunks=3),   # square projection
    Config("nq4_nc4", n_qubits=4, n_chunks=4),   # small projection
]

# Models: (model_type, group_label)
MODEL_SPECS = [
    ("vqc-claqs",           "vqc_noiseless"),
    ("vqc-claqs-classical", "classical_control"),
]

SEEDS  = [0, 1, 2]
EPOCHS = 12
BOOT   = 2000
RNG    = np.random.default_rng(20260519)

# Paths
TRAIN_CACHE  = Path("runs/emb_cache/train_t1_tok128_lim1024.pt")
VAL_CACHE    = Path("runs/emb_cache/val_t1_tok128_lim1024.pt")
A1_CACHE_DIR = Path("noisy_results/A1/cache")
OUT_DIR      = Path("experiment_less_qubits")
CKPT_DIR     = OUT_DIR / "checkpoints"
RESULTS_DIR  = OUT_DIR / "results"

COLS = ["config", "n_qubits", "n_chunks", "proj_params", "vqc_params",
        "group", "model_type", "seed",
        "auprc", "auprc_ci_lo", "auprc_ci_hi",
        "f1", "precision", "recall", "threshold_used",
        "ckpt", "git_sha", "timestamp"]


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


def _ckpt_path(cfg: Config, model_type: str, seed: int) -> Path:
    return CKPT_DIR / cfg.name / f"emb_{model_type}_s{seed}.pt"


def _make_args(cfg: Config, model_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        encoder        = "distilbert-base-uncased",
        dataset_config = "toxicchat0124",
        epochs         = EPOCHS,
        batch_size     = 16,
        lr             = 1e-3,
        max_turns      = 1,
        max_tokens     = 128,
        proj_dim       = 32,        # ignored for vqc-claqs (auto-computed from n_chunks/n_qubits)
        hidden_dim     = cfg.n_qubits,  # match output width to n_qubits
        n_qubits       = cfg.n_qubits,
        q_layers       = 2,
        q_depth        = 3,
        focal_gamma    = 2.0,
        fbeta          = 0.5,
        limit          = 1024,
        seeds          = len(SEEDS),
        n_uploads      = 4,
        n_measure      = 2,
        n_chunks       = cfg.n_chunks,
        noise_type     = "none",
        noise_p        = 0.0,
        ckpt_tag       = "",
        out_dir        = str(CKPT_DIR / cfg.name),
        embed_cache_dir = "runs/emb_cache",
        model_type     = model_type,
        run_all        = False,
        run_amp        = False,
        run_full       = False,
    )


@torch.no_grad()
def _probs(model, emb: torch.Tensor, batch: int = 64) -> np.ndarray:
    out = []
    for s in range(0, emb.shape[0], batch):
        lg = model(emb[s:s + batch])
        out.extend(torch.softmax(lg, dim=-1)[:, 1].cpu().tolist())
    return np.asarray(out)


def _auprc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_training(train_ds: EmbeddingDataset, val_ds: EmbeddingDataset,
                 skip_existing: bool = True) -> None:
    device = torch.device("cpu")
    for cfg in CONFIGS:
        proj = cfg.proj_dim
        print(f"\n{'='*64}")
        print(f"  CONFIG {cfg.name}  "
              f"proj 768->{proj} ({cfg.proj_params:,} params)  "
              f"vqc={cfg.vqc_params} params")
        print(f"{'='*64}")
        for (mt, group) in MODEL_SPECS:
            for seed in SEEDS:
                cp = _ckpt_path(cfg, mt, seed)
                if skip_existing and cp.exists():
                    print(f"  [skip] {cfg.name}/{cp.name}")
                    continue
                cp.parent.mkdir(parents=True, exist_ok=True)
                args = _make_args(cfg, mt)
                print(f"\n  -- {cfg.name}  {group}  seed={seed} --")
                train_one(args, mt, train_ds, val_ds, device, seed)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_evaluation() -> tuple[dict, np.ndarray]:
    device = torch.device("cpu")
    sha    = _git_sha()

    pm_files = sorted(glob.glob(str(A1_CACHE_DIR / "test_a1_pm_*.pt")))
    assert pm_files, "A1 PM cache missing"
    pm_ds  = EmbeddingDataset(pm_files[-1])
    pm_emb = pm_ds.embeddings.to(device)
    pm_y   = np.asarray(pm_ds.get_labels())
    n_pm   = len(pm_y)
    print(f"\n[eval] PM held-out: N={n_pm}  pos_rate={pm_y.mean():.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "less_qubits_results.csv"
    fh = csv_path.open("w", newline="", encoding="utf-8")
    w  = csv.DictWriter(fh, fieldnames=COLS); w.writeheader()

    probs_by: dict[tuple, list] = {}  # (cfg.name, group) -> [prob arrays]

    for cfg in CONFIGS:
        for (mt, group) in MODEL_SPECS:
            for seed in SEEDS:
                cp = _ckpt_path(cfg, mt, seed)
                if not cp.exists():
                    print(f"  [MISSING] {cp}")
                    continue

                model, ckpt = _load_checkpoint(cp, device)
                thr = float(ckpt.get("val_threshold") or 0.5)
                p   = _probs(model, pm_emb)
                m   = compute_metrics(pm_y.tolist(), p.tolist(),
                                      threshold=thr, beta=0.5)

                vals = []
                for _ in range(BOOT):
                    b = RNG.integers(0, n_pm, n_pm)
                    if pm_y[b].sum() == 0:
                        continue
                    vals.append(_auprc(pm_y[b], p[b]))
                lo = float(np.percentile(vals, 2.5))
                hi = float(np.percentile(vals, 97.5))

                w.writerow({
                    "config": cfg.name, "n_qubits": cfg.n_qubits,
                    "n_chunks": cfg.n_chunks, "proj_params": cfg.proj_params,
                    "vqc_params": cfg.vqc_params,
                    "group": group, "model_type": mt, "seed": seed,
                    "auprc": round(m.auprc, 6),
                    "auprc_ci_lo": round(lo, 6), "auprc_ci_hi": round(hi, 6),
                    "f1": round(m.f1, 6), "precision": round(m.precision, 6),
                    "recall": round(m.recall, 6),
                    "threshold_used": round(thr, 6),
                    "ckpt": cp.name, "git_sha": sha,
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                })
                probs_by.setdefault((cfg.name, group), []).append(p)
                print(f"  {cfg.name}  {group:<20} s{seed}: "
                      f"AUPRC={m.auprc:.4f} [{lo:.4f},{hi:.4f}]")
                del model

    fh.close()
    print(f"\n[eval] CSV -> {csv_path}")
    return probs_by, pm_y


# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------

def print_results(probs_by: dict, pm_y: np.ndarray) -> None:
    print("\n" + "=" * 72)
    print("  LESS-QUBITS / SMALLER-PROJECTION EXPERIMENT  (ToxicChat PM held-out)")
    print("  Each config: same A1 protocol, matched in-slot control, 3 seeds")
    print("=" * 72)

    print(f"\n  {'Config':<10}  {'Projection':<18}  "
          f"{'vqc_noiseless':>14}  {'classical_ctrl':>14}  "
          f"{'Gap':>8}  {'95% CI':>20}  verdict")
    print("  " + "-" * 95)

    n_pm = len(pm_y)
    for cfg in CONFIGS:
        nz_probs   = probs_by.get((cfg.name, "vqc_noiseless"),   [])
        ctrl_probs = probs_by.get((cfg.name, "classical_control"), [])

        if not nz_probs or not ctrl_probs:
            print(f"  {cfg.name:<10}  (missing data)")
            continue

        nz_mean   = np.mean([_auprc(pm_y, p) for p in nz_probs])
        ctrl_mean = np.mean([_auprc(pm_y, p) for p in ctrl_probs])
        gap       = nz_mean - ctrl_mean

        bd = []
        for _ in range(BOOT):
            b = RNG.integers(0, n_pm, n_pm)
            if pm_y[b].sum() == 0:
                continue
            c = np.mean([_auprc(pm_y[b], pr[b]) for pr in ctrl_probs])
            bd.append(np.mean([_auprc(pm_y[b], pr[b]) for pr in nz_probs]) - c)
        lo, hi = np.percentile(bd, [2.5, 97.5])

        if lo > 0:
            verd = "quantum sig. better"
        elif hi < 0:
            verd = "classical sig. better"
        else:
            verd = "tied (n.s.)"

        proj_str = f"768->{cfg.proj_dim} ({cfg.proj_params//1000}k)"
        print(f"  {cfg.name:<10}  {proj_str:<18}  "
              f"{nz_mean:>14.4f}  {ctrl_mean:>14.4f}  "
              f"{gap:>+8.4f}  [{lo:+.4f},{hi:+.4f}]  {verd}")

    print("=" * 72)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--no-skip",   action="store_true")
    args = p.parse_args()

    if not args.eval_only:
        assert TRAIN_CACHE.exists(), f"Missing: {TRAIN_CACHE}"
        assert VAL_CACHE.exists(),   f"Missing: {VAL_CACHE}"
        train_ds = EmbeddingDataset(TRAIN_CACHE)
        val_ds   = EmbeddingDataset(VAL_CACHE)
        print(f"[lq] Train: {len(train_ds)} rows  Val: {len(val_ds)} rows")
        run_training(train_ds, val_ds, skip_existing=not args.no_skip)

    probs_by, pm_y = run_evaluation()
    print_results(probs_by, pm_y)


if __name__ == "__main__":
    main()
