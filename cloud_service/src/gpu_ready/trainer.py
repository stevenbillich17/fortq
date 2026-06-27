from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..metrics import compute_metrics


class FocalLoss(nn.Module):
    """Port of src/train.py:FocalLoss."""

    def __init__(self, weight: torch.Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


def class_weights(labels: torch.Tensor, device) -> torch.Tensor:
    n_total = int(labels.numel())
    n_pos = int(labels.sum())
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return torch.ones(2, device=device)
    return torch.tensor(
        [n_total / (2.0 * n_neg), n_total / (2.0 * n_pos)], device=device
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainResult:
    model_type: str
    seed:       int
    best_auprc: float
    precision:  float
    recall:     float
    f1:         float
    ece:        float
    brier:      float
    threshold:  float
    best_epoch: int
    n_params:   int
    train_time_per_epoch: float
    grad_stats: list | None = None   # per-epoch circuit-weight gradient stats


@torch.no_grad()
def predict_probs(model: nn.Module, emb: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, emb.shape[0], batch):
        lg = model(emb[s:s + batch])
        out.append(torch.softmax(lg, dim=-1)[:, 1].float().cpu().numpy())
    return np.concatenate(out)


def train_one_gpu(
    model:      nn.Module,
    model_type: str,
    train_emb:  torch.Tensor,   # [N, turns, d] on device
    train_y:    torch.Tensor,   # [N] long on device
    val_emb:    torch.Tensor,
    val_y:      torch.Tensor,
    device:     torch.device,
    *,
    epochs:      int = 12,
    batch_size:  int = 16,
    lr:          float = 1e-3,
    focal_gamma: float = 2.0,
    fbeta:       float = 0.5,
    seed:        int = 0,
    ckpt_path:   Path | None = None,
    track_grads: str | None = None,   # parameter-name substring, e.g. "qlayer.weights"
    verbose:     bool = True,
) -> TrainResult:
    set_seed(seed)
    model = model.to(device)

    n = train_emb.shape[0]
    y_np = train_y.cpu().numpy()
    n_pos = int(y_np.sum())
    n_neg = n - n_pos
    # Minority up-sampling weights (= src/train.py:_make_sampler)
    if n_pos == 0 or n_neg == 0:
        sample_w = torch.ones(n, device=device)
    else:
        w_pos = n_neg / n_pos
        sample_w = torch.where(
            train_y == 1,
            torch.tensor(w_pos, device=device, dtype=torch.float),
            torch.tensor(1.0, device=device, dtype=torch.float),
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    criterion = FocalLoss(weight=class_weights(train_y, device), gamma=focal_gamma).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    best = dict(auprc=-1.0, precision=0.0, recall=0.0, f1=0.0,
                ece=0.0, brier=0.0, threshold=0.5, epoch=0)
    grad_stats: list[dict] = []

    gen = torch.Generator(device="cpu").manual_seed(seed)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        idx = torch.multinomial(sample_w.cpu(), n, replacement=True, generator=gen).to(device)
        ep_loss, n_batches = 0.0, 0
        ep_gsq, ep_gsum, ep_gcnt = 0.0, 0.0, 0
        for s in range(0, n, batch_size):
            b = idx[s:s + batch_size]
            logits = model(train_emb[b])
            loss = criterion(logits, train_y[b])
            optimizer.zero_grad()
            loss.backward()
            if track_grads is not None:
                for name, p in model.named_parameters():
                    if track_grads in name and p.grad is not None:
                        g = p.grad.detach()
                        ep_gsum += float(g.sum())
                        ep_gsq += float((g ** 2).sum())
                        ep_gcnt += g.numel()
            optimizer.step()
            ep_loss += float(loss.detach())
            n_batches += 1
        scheduler.step()

        p_val = predict_probs(model, val_emb)
        m = compute_metrics(val_y.cpu().tolist(), p_val.tolist(), beta=fbeta)

        if track_grads is not None and ep_gcnt > 0:
            mean_g = ep_gsum / ep_gcnt
            var_g = ep_gsq / ep_gcnt - mean_g ** 2
            grad_stats.append({"epoch": epoch, "grad_mean": mean_g,
                               "grad_var": var_g, "grad_rms": (ep_gsq / ep_gcnt) ** 0.5})

        if verbose:
            print(f"  Ep {epoch:02d}/{epochs} | loss={ep_loss / max(n_batches,1):.4f} | "
                  f"val auprc={m.auprc:.4f} f1={m.f1:.4f} (thr={m.threshold:.2f})")

        if m.auprc > best["auprc"]:
            best.update(auprc=m.auprc, precision=m.precision, recall=m.recall,
                        f1=m.f1, ece=m.ece, brier=m.brier,
                        threshold=m.threshold, epoch=epoch)
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "model_type": model_type,
                    "seed": seed,
                    "best_auprc": best["auprc"],
                    "val_threshold": best["threshold"],
                    "best_epoch": epoch,
                    "n_params": n_params,
                    "backend": "gpu_ready",
                }, ckpt_path)

    # restore best weights for immediate evaluation
    if ckpt_path is not None and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])

    return TrainResult(
        model_type=model_type, seed=seed,
        best_auprc=best["auprc"], precision=best["precision"],
        recall=best["recall"], f1=best["f1"], ece=best["ece"],
        brier=best["brier"], threshold=best["threshold"],
        best_epoch=best["epoch"], n_params=n_params,
        train_time_per_epoch=(time.time() - t0) / max(epochs, 1),
        grad_stats=grad_stats or None,
    )
