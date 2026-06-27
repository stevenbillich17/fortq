"""
Sparse-projection angle-encoding experiment on ToxicChat.

Why sparse projection?
  Dense Linear(768->8): 6,152 learned params
  Sparse(768->8, k=48):   392 learned params  (8 × (48+1))

The sparsity pattern (which 48 dims each output sees) is fixed using a seeded
RNG — only the 48 weights and bias per output are trained. This is motivated
by the Johnson-Lindenstrauss lemma: a random linear map from high to low
dimension preserves pairwise distances with high probability. The network
learns to re-weight those random projections, not to pick them.


Run:
  venv\\Scripts\\python.exe -m experiment_angle_encoding.run_sparse_proj
  venv\\Scripts\\python.exe -m experiment_angle_encoding.run_sparse_proj --eval-only
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.embed import EmbeddingDataset
from src.metrics import compute_metrics
from src.train import FocalLoss, _class_weights, _make_sampler
from src.vqc import VQCBlock

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

N_QUBITS    = 8
Q_DEPTH     = 10
K_SPARSE    = 48     # connections per output neuron → 8×(48+1) = 392 proj params
PROJ_SEED   = 42     # fixed RNG for sparsity pattern
EPOCHS      = 12
BATCH_SIZE  = 16
LR          = 1e-3
SEEDS       = [0, 1, 2]
BOOT        = 2000
RNG         = np.random.default_rng(20260519)

TRAIN_CACHE  = Path("runs/emb_cache/train_t1_tok128_lim1024.pt")
VAL_CACHE    = Path("runs/emb_cache/val_t1_tok128_lim1024.pt")
A1_CACHE_DIR = Path("noisy_results/A1/cache")
OUT_DIR      = Path("experiment_angle_encoding")
CKPT_DIR     = OUT_DIR / "checkpoints_sparse"
RESULTS_DIR  = OUT_DIR / "results"

MODEL_SPECS = [
    ("vqc-sparse",       "vqc_sparse"),
    ("classical-sparse", "classical_sparse"),
]

COLS = ["group", "model_type", "seed", "n_params",
        "auprc", "auprc_ci_lo", "auprc_ci_hi",
        "f1", "precision", "recall", "threshold_used",
        "ckpt", "git_sha", "timestamp"]


# ---------------------------------------------------------------------------
# Sparse projection
# ---------------------------------------------------------------------------

class SparseProjection(nn.Module):
    """
    Sparse linear map 768 -> out_features.

    Each output neuron connects to k randomly selected input dims (fixed at
    init). Only the k weights and bias per output are trainable — the sparsity
    pattern itself is not learned.

    Params: out_features * (k + 1)
    Input:  [B, 768]
    Output: [B, out_features], values in (-1, 1) via tanh
    """

    def __init__(self, in_features: int = 768, out_features: int = 8,
                 k: int = 48, seed: int = 42) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        indices = np.stack([
            rng.choice(in_features, size=k, replace=False)
            for _ in range(out_features)
        ])
        self.register_buffer("idx", torch.tensor(indices, dtype=torch.long))
        self.weight = nn.Parameter(torch.empty(out_features, k))
        self.bias   = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 768]
        sel = x[:, self.idx]                                   # [B, out, k]
        out = (sel * self.weight.unsqueeze(0)).sum(dim=-1) + self.bias  # [B, out]
        return torch.tanh(out)

    def n_params(self) -> int:
        return self.weight.numel() + self.bias.numel()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class AngleClassicalBlock(nn.Module):
    """q_depth stacked Linear(n_qubits->n_qubits)+tanh — same as run_angle_enc."""

    def __init__(self, n_qubits: int = 8, q_depth: int = 10) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(n_qubits, n_qubits) for _ in range(q_depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = torch.tanh(layer(h))
        return h


class SparseAngleClassifier(nn.Module):
    """
    BERT [B,1,768] -> mean -> [B,768]
      -> SparseProjection(768->8, k=48)  [392 params, same for both]
      -> VQCBlock / AngleClassicalBlock
      -> head -> [B, 2]
    """

    BERT_DIM = 768

    def __init__(self, model_type: str) -> None:
        super().__init__()
        self.model_type = model_type

        self.proj = SparseProjection(
            in_features=self.BERT_DIM, out_features=N_QUBITS,
            k=K_SPARSE, seed=PROJ_SEED
        )

        if model_type == "vqc-sparse":
            self.block = VQCBlock(n_qubits=N_QUBITS, q_depth=Q_DEPTH)
        elif model_type == "classical-sparse":
            self.block = AngleClassicalBlock(n_qubits=N_QUBITS, q_depth=Q_DEPTH)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.head = nn.Sequential(
            nn.LayerNorm(N_QUBITS),
            nn.Linear(N_QUBITS, N_QUBITS * 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(N_QUBITS * 4, 2),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        x = embedding.mean(dim=1)   # [B, 768]
        h = self.proj(x)            # [B, 8], tanh-bounded
        h = self.block(h)           # [B, 8]
        return self.head(h)         # [B, 2]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _ckpt_path(model_type: str, seed: int) -> Path:
    return CKPT_DIR / f"emb_{model_type}_s{seed}.pt"


def train_one(model_type: str,
              train_ds: EmbeddingDataset,
              val_ds:   EmbeddingDataset,
              device:   torch.device,
              seed:     int) -> None:
    _set_seed(seed)

    model    = SparseAngleClassifier(model_type).to(device)
    n_params = model.n_params()
    print(f"\n{'='*60}")
    print(f"  [{model_type.upper()}]  seed={seed}  params={n_params:,}")
    print(f"{'='*60}")

    train_labels = train_ds.get_labels()
    sampler      = _make_sampler(train_labels)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-6
    )
    cw        = _class_weights(train_labels, device)
    criterion = FocalLoss(weight=cw, gamma=2.0)
    print(f"  class weights: neg={cw[0]:.3f}  pos={cw[1]:.3f}")

    best_auprc = -1.0
    best_thr   = 0.5
    cp         = _ckpt_path(model_type, seed)
    cp.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in tqdm(train_loader, leave=False):
            emb    = batch["embedding"].to(device)
            labels = batch["label"].to(device)
            logits = model(emb)
            loss   = criterion(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        labels_all, probs_all = [], []
        with torch.no_grad():
            for batch in val_loader:
                emb    = batch["embedding"].to(device)
                labels = batch["label"].to(device)
                logits = model(emb)
                probs  = torch.softmax(logits, dim=-1)[:, 1]
                labels_all.extend(labels.cpu().tolist())
                probs_all.extend(probs.cpu().tolist())

        scheduler.step()
        val_m = compute_metrics(labels_all, probs_all, beta=0.5)
        print(f"  Ep {epoch:02d}/{EPOCHS} | "
              f"val auprc={val_m.auprc:.4f} "
              f"p={val_m.precision:.4f} r={val_m.recall:.4f} "
              f"f1={val_m.f1:.4f} (thr={val_m.threshold:.2f})")

        if val_m.auprc > best_auprc:
            best_auprc = val_m.auprc
            best_thr   = val_m.threshold
            torch.save({
                "model_state_dict": {k: v.clone() for k, v in model.state_dict().items()},
                "model_type":       model_type,
                "n_qubits":         N_QUBITS,
                "q_depth":          Q_DEPTH,
                "k_sparse":         K_SPARSE,
                "proj_seed":        PROJ_SEED,
                "seed":             seed,
                "best_auprc":       best_auprc,
                "val_threshold":    best_thr,
                "n_params":         n_params,
            }, cp)
            print(f"    >> saved  auprc={best_auprc:.4f}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def _probs(model: nn.Module, emb: torch.Tensor, batch: int = 64) -> np.ndarray:
    out = []
    for s in range(0, emb.shape[0], batch):
        lg = model(emb[s:s + batch])
        out.extend(torch.softmax(lg, dim=-1)[:, 1].cpu().tolist())
    return np.asarray(out)


def _auprc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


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
    csv_path = RESULTS_DIR / "sparse_proj_results.csv"
    fh = csv_path.open("w", newline="", encoding="utf-8")
    w  = csv.DictWriter(fh, fieldnames=COLS)
    w.writeheader()

    probs_by: dict[str, list] = {}

    for (mt, group) in MODEL_SPECS:
        for seed in SEEDS:
            cp = _ckpt_path(mt, seed)
            if not cp.exists():
                print(f"  [MISSING] {cp}")
                continue

            ckpt  = torch.load(cp, map_location=device, weights_only=False)
            model = SparseAngleClassifier(mt).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            thr = float(ckpt.get("val_threshold") or 0.5)
            p   = _probs(model, pm_emb)
            m   = compute_metrics(pm_y.tolist(), p.tolist(), threshold=thr, beta=0.5)

            vals = []
            for _ in range(BOOT):
                b = RNG.integers(0, n_pm, n_pm)
                if pm_y[b].sum() == 0:
                    continue
                vals.append(_auprc(pm_y[b], p[b]))
            lo = float(np.percentile(vals, 2.5))
            hi = float(np.percentile(vals, 97.5))

            w.writerow({
                "group": group, "model_type": mt, "seed": seed,
                "n_params": ckpt.get("n_params", ""),
                "auprc": round(m.auprc, 6),
                "auprc_ci_lo": round(lo, 6), "auprc_ci_hi": round(hi, 6),
                "f1": round(m.f1, 6), "precision": round(m.precision, 6),
                "recall": round(m.recall, 6), "threshold_used": round(thr, 6),
                "ckpt": cp.name, "git_sha": sha,
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            })
            probs_by.setdefault(group, []).append(p)
            print(f"  {group:<22} s{seed}: AUPRC={m.auprc:.4f} [{lo:.4f},{hi:.4f}]")
            del model

    fh.close()
    print(f"\n[eval] CSV -> {csv_path}")
    return probs_by, pm_y


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def print_results(probs_by: dict, pm_y: np.ndarray) -> None:
    print("\n" + "=" * 72)
    print("  SPARSE-PROJECTION ANGLE-ENCODING EXPERIMENT  (ToxicChat PM held-out)")
    print(f"  Projection: Sparse(768->8, k={K_SPARSE}) = {N_QUBITS*(K_SPARSE+1)} params")
    print(f"  Encoding:   angle (data re-uploading, q_depth={Q_DEPTH})")
    print("=" * 72)

    vqc_probs  = probs_by.get("vqc_sparse",       [])
    ctrl_probs = probs_by.get("classical_sparse",  [])

    if not vqc_probs or not ctrl_probs:
        print("  Missing data for gap computation.")
        return

    vqc_mean  = np.mean([_auprc(pm_y, p) for p in vqc_probs])
    ctrl_mean = np.mean([_auprc(pm_y, p) for p in ctrl_probs])
    gap       = vqc_mean - ctrl_mean

    n_pm = len(pm_y)
    bd   = []
    for _ in range(BOOT):
        b = RNG.integers(0, n_pm, n_pm)
        if pm_y[b].sum() == 0:
            continue
        c = np.mean([_auprc(pm_y[b], pr[b]) for pr in ctrl_probs])
        bd.append(np.mean([_auprc(pm_y[b], pr[b]) for pr in vqc_probs]) - c)
    lo, hi = float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))

    if lo > 0:
        verd = "QUANTUM SIG. BETTER"
    elif hi < 0:
        verd = "classical sig. better"
    else:
        verd = "tied (n.s.)"

    proj_p = N_QUBITS * (K_SPARSE + 1)
    vqc_p  = Q_DEPTH * N_QUBITS * 3
    cls_p  = Q_DEPTH * (N_QUBITS * N_QUBITS + N_QUBITS)

    print(f"\n  vqc_sparse      AUPRC = {vqc_mean:.4f}  "
          f"(proj={proj_p} + circuit={vqc_p} + head~370 = ~{proj_p+vqc_p+370} params)")
    print(f"  classical_sparse AUPRC = {ctrl_mean:.4f}  "
          f"(proj={proj_p} + mlp={cls_p} + head~370 = ~{proj_p+cls_p+370} params)")
    print(f"\n  Gap (quantum - classical) = {gap:+.4f}")
    print(f"  95% CI = [{lo:+.4f}, {hi:+.4f}]")
    print(f"\n  Verdict: {verd}")

    print("\n  Context (angle-encoding experiments, same PM held-out):")
    print("    dense proj  Linear(768->8)  [6,152]:  quantum=0.9097  classical=0.9316  gap=-0.022  sig")
    print(f"    sparse proj Sparse(768->8, k={K_SPARSE}) [{proj_p}]:  "
          f"quantum={vqc_mean:.4f}  classical={ctrl_mean:.4f}  gap={gap:+.4f}  {verd.lower()}")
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

        for (mt, _) in MODEL_SPECS:
            m = SparseAngleClassifier(mt)
            print(f"  {mt}: {m.n_params():,} total trainable params  "
                  f"(proj={m.proj.n_params()} sparse params)")

        for (mt, group) in MODEL_SPECS:
            for seed in SEEDS:
                cp = _ckpt_path(mt, seed)
                if not args.no_skip and cp.exists():
                    print(f"  [skip] {cp.name}")
                    continue
                train_one(mt, train_ds, val_ds, torch.device("cpu"), seed)

    probs_by, pm_y = run_evaluation()
    print_results(probs_by, pm_y)


if __name__ == "__main__":
    main()
