from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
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
from src.vqc import VQCBlockCLAQS
from src.claqs_classical import CLAQSClassicalBlock

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

N_QUBITS   = 9
N_CHUNKS   = 2
CHUNK_SIZE = 2 ** N_QUBITS   # 512
BERT_DIM   = 768
# 2 x 512 = 1024 > 768 → overlap = 256 dims, no zero-padding

Q_DEPTH    = 3
EPOCHS     = 12
BATCH_SIZE = 16
LR         = 1e-3
SEEDS      = [0, 1, 2]
BOOT       = 2000
RNG        = np.random.default_rng(20260519)

TRAIN_CACHE  = Path("runs/emb_cache/train_t1_tok128_lim1024.pt")
VAL_CACHE    = Path("runs/emb_cache/val_t1_tok128_lim1024.pt")
A1_CACHE_DIR = Path("noisy_results/A1/cache")
OUT_DIR      = Path("experiment_no_learning_projection")
CKPT_DIR     = OUT_DIR / "checkpoints_overlap"
RESULTS_DIR  = OUT_DIR / "results"

MODEL_SPECS = [
    ("vqc-claqs",           "vqc_noiseless"),
    ("vqc-claqs-classical", "classical_control"),
]

# ---------------------------------------------------------------------------
# Stride-3 chunk indices (computed once at import time)
# ---------------------------------------------------------------------------
# Partition 768 dims into three groups of 256 by (index % 3):
#   group A: shared by both chunks  (i%3 == 0)
#   group B: chunk 1 only           (i%3 == 1)
#   group C: chunk 2 only           (i%3 == 2)
_grp_A = torch.arange(0, BERT_DIM, 3)   # [0, 3, 6, ..., 765]  — 256 dims
_grp_B = torch.arange(1, BERT_DIM, 3)   # [1, 4, 7, ..., 766]  — 256 dims
_grp_C = torch.arange(2, BERT_DIM, 3)   # [2, 5, 8, ..., 767]  — 256 dims

CHUNK1_IDX = torch.sort(torch.cat([_grp_A, _grp_B])).values   # 512 dims
CHUNK2_IDX = torch.sort(torch.cat([_grp_A, _grp_C])).values   # 512 dims

assert CHUNK1_IDX.shape[0] == CHUNK_SIZE
assert CHUNK2_IDX.shape[0] == CHUNK_SIZE
assert len(set(CHUNK1_IDX.tolist()) & set(CHUNK2_IDX.tolist())) == 256   # overlap


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class OverlapChunksClassifier(nn.Module):
    """
    BERT CLS [B, 1, 768]
      -> mean pool -> [B, 768]
      -> stride-3 index select -> chunk1 [B, 512], chunk2 [B, 512]
      -> cat -> [B, 1024]
      -> VQCBlockCLAQS / CLAQSClassicalBlock (n_qubits=9, n_chunks=2)
      -> head -> [B, 2]

    Zero learned projection parameters.
    """

    def __init__(self, model_type: str) -> None:
        super().__init__()
        self.model_type = model_type

        if model_type == "vqc-claqs":
            self.block = VQCBlockCLAQS(
                n_qubits=N_QUBITS, q_depth=Q_DEPTH, n_chunks=N_CHUNKS
            )
        elif model_type == "vqc-claqs-classical":
            self.block = CLAQSClassicalBlock(
                n_qubits=N_QUBITS, q_depth=Q_DEPTH, n_chunks=N_CHUNKS
            )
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
        x  = embedding.mean(dim=1)                          # [B, 768]
        c1 = x[:, CHUNK1_IDX.to(x.device)]                 # [B, 512]
        c2 = x[:, CHUNK2_IDX.to(x.device)]                 # [B, 512]
        h  = self.block(torch.cat([c1, c2], dim=-1))        # [B, 9]
        return self.head(h)                                  # [B, 2]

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

    model    = OverlapChunksClassifier(model_type).to(device)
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
                "n_chunks":         N_CHUNKS,
                "q_depth":          Q_DEPTH,
                "chunk1_idx":       CHUNK1_IDX,
                "chunk2_idx":       CHUNK2_IDX,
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

    COLS = ["group", "model_type", "seed", "n_params",
            "auprc", "auprc_ci_lo", "auprc_ci_hi",
            "f1", "precision", "recall", "threshold_used",
            "ckpt", "git_sha", "timestamp"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "overlap_chunks_results.csv"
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
            model = OverlapChunksClassifier(mt).to(device)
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
    print("  OVERLAP-CHUNKS EXPERIMENT  (ToxicChat PM held-out)")
    print("  9 qubits, 2 chunks of 512, stride-3 interleaved overlap (256 shared dims)")
    print("  Zero learned projection parameters")
    print("=" * 72)

    nz_probs   = probs_by.get("vqc_noiseless",    [])
    ctrl_probs = probs_by.get("classical_control", [])

    if not nz_probs or not ctrl_probs:
        print("  Missing data for gap computation.")
        return

    nz_mean   = np.mean([_auprc(pm_y, p) for p in nz_probs])
    ctrl_mean = np.mean([_auprc(pm_y, p) for p in ctrl_probs])
    gap       = nz_mean - ctrl_mean

    n_pm = len(pm_y)
    bd   = []
    for _ in range(BOOT):
        b = RNG.integers(0, n_pm, n_pm)
        if pm_y[b].sum() == 0:
            continue
        c = np.mean([_auprc(pm_y[b], pr[b]) for pr in ctrl_probs])
        bd.append(np.mean([_auprc(pm_y[b], pr[b]) for pr in nz_probs]) - c)
    lo, hi = float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))

    if lo > 0:
        verd = "QUANTUM SIG. BETTER"
    elif hi < 0:
        verd = "classical sig. better"
    else:
        verd = "tied (n.s.)"

    print(f"\n  vqc_noiseless    AUPRC = {nz_mean:.4f}  (3 seeds)")
    print(f"  classical_ctrl   AUPRC = {ctrl_mean:.4f}  (3 seeds)")
    print(f"\n  Gap (quantum - classical) = {gap:+.4f}")
    print(f"  95% CI = [{lo:+.4f}, {hi:+.4f}]")
    print(f"\n  Verdict: {verd}")

    print("\n  Context (no-projection experiments):")
    print("    3 chunks x 256, 8q, sequential (run_no_proj): "
          "quantum=0.7509  classical=0.9198  gap=-0.169  sig")
    print(f"    2 chunks x 512, 9q, stride-3  (overlap):     "
          f"quantum={nz_mean:.4f}  classical={ctrl_mean:.4f}  "
          f"gap={gap:+.4f}  {verd.lower()}")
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
            m = OverlapChunksClassifier(mt)
            print(f"  {mt}: {m.n_params():,} total trainable params")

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
