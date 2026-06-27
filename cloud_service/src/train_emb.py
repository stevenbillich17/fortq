from __future__ import annotations

import argparse
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .embed     import EmbeddingDataset, build_embedding_cache
from .metrics   import compute_metrics
from .model_emb import EmbeddingClassifier
from .train     import FocalLoss, _class_weights, _make_sampler


# ---------------------------------------------------------------------------
# Projection variant helpers (used by proj_ablation experiment)
# ---------------------------------------------------------------------------

class _FixedRandomProj(nn.Module):
    """Non-trainable orthonormal random projection: d_enc → out_dim."""
    def __init__(self, d_enc: int, out_dim: int, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator()
        gen.manual_seed(seed)
        W, _ = torch.linalg.qr(torch.randn(d_enc, out_dim, generator=gen))
        self.register_buffer("W", W)  # [d_enc, out_dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(F.linear(x, self.W.T))  # identical shape to trainable proj


def apply_proj_variant(model: EmbeddingClassifier, variant: str, d_enc: int) -> None:
    """
    Mutate model.proj in-place to implement the requested projection ablation.
    Called immediately after model construction, before training starts.

    variant:
      "trainable"    — no-op (default behaviour)
      "frozen"       — freeze Linear weights at their random init; LayerNorm still trains
      "random_fixed" — replace proj with a fixed orthonormal random map (no trained params)
    """
    if variant == "trainable":
        return
    if variant == "frozen":
        for p in model.proj.parameters():
            p.requires_grad_(False)
    elif variant == "random_fixed":
        out_dim = model.proj[0].out_features
        model.proj = _FixedRandomProj(d_enc, out_dim, seed=42)
    else:
        raise ValueError(f"Unknown proj_variant '{variant}'. "
                         "Choose: trainable | frozen | random_fixed")


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_epoch(
    model:     EmbeddingClassifier,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    device:    torch.device,
    train:     bool,
    fbeta:     float = 0.5,
):
    model.train(train)
    total_loss = 0.0
    labels_all: list[int]   = []
    probs_all:  list[float] = []

    for batch in tqdm(loader, leave=False):
        embedding = batch["embedding"].to(device)
        labels    = batch["label"].to(device)

        with torch.set_grad_enabled(train):
            logits = model(embedding)
            loss   = criterion(logits, labels)
            if train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        total_loss += float(loss.item()) * labels.size(0)
        probs = torch.softmax(logits.detach(), dim=-1)[:, 1]
        labels_all.extend(labels.detach().cpu().tolist())
        probs_all.extend(probs.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    metrics  = compute_metrics(labels_all, probs_all, beta=fbeta)
    return avg_loss, metrics


# ---------------------------------------------------------------------------
# Single-model, single-seed training
# ---------------------------------------------------------------------------

@dataclass
class TrainResult:
    model_type: str
    best_auprc: float
    precision:  float
    recall:     float
    f1:         float
    ece:        float
    brier:      float
    threshold:  float
    best_epoch: int
    train_loss_final:     float
    train_time_per_epoch: float
    n_params:   int
    seed:       int


def train_one(
    args,
    model_type: str,
    train_ds:   EmbeddingDataset,
    val_ds:     EmbeddingDataset,
    device:     torch.device,
    seed:       int = 0,
) -> TrainResult:
    _set_seed(seed)

    train_labels = train_ds.get_labels()
    sampler      = _make_sampler(train_labels)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size)

    d_enc = getattr(args, "bert_dim", 768)
    model = EmbeddingClassifier(
        bert_dim   = d_enc,
        proj_dim   = args.proj_dim,
        hidden_dim = args.hidden_dim,
        n_qubits   = args.n_qubits,
        q_layers   = args.q_layers,
        q_depth    = args.q_depth,
        model_type = model_type,
        n_uploads  = args.n_uploads,
        n_measure  = args.n_measure,
        n_chunks   = args.n_chunks,
        noise_type = getattr(args, "noise_type", "none"),
        noise_p    = getattr(args, "noise_p", 0.0),
    ).to(device)

    proj_variant = getattr(args, "proj_variant", "trainable")
    if proj_variant != "trainable":
        apply_proj_variant(model, proj_variant, d_enc)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*64}")
    print(f"  [{model_type.upper()}]  seed={seed}  trainable params: {n_params:,}")
    print(f"{'='*64}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    cw        = _class_weights(train_labels, device)
    criterion = FocalLoss(weight=cw, gamma=args.focal_gamma)
    print(f"  class weights: neg={cw[0]:.3f}  pos={cw[1]:.3f}")

    best_auprc                 = -1.0
    best_p = best_r = best_f1 = 0.0
    best_ece = best_brier = best_thr = 0.0
    best_epoch                 = 0
    last_train_loss            = float("nan")
    tag = getattr(args, "ckpt_tag", "") or ""
    fname = f"emb_{model_type}{('_' + tag) if tag else ''}_s{seed}.pt"
    out_path = Path(args.out_dir) / fname
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_train_start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_m = run_epoch(
            model, train_loader, optimizer, criterion, device, True, args.fbeta
        )
        val_loss, val_m = run_epoch(
            model, val_loader, None, criterion, device, False, args.fbeta
        )
        scheduler.step()
        last_train_loss = train_loss

        print(
            f"  Ep {epoch:02d}/{args.epochs} | "
            f"train loss={train_loss:.4f} f1={train_m.f1:.4f} | "
            f"val loss={val_loss:.4f} "
            f"p={val_m.precision:.4f} r={val_m.recall:.4f} "
            f"f1={val_m.f1:.4f} auprc={val_m.auprc:.4f} (thr={val_m.threshold:.2f})"
        )

        if val_m.auprc > best_auprc:
            best_auprc              = val_m.auprc
            best_p, best_r, best_f1 = val_m.precision, val_m.recall, val_m.f1
            best_ece, best_brier    = val_m.ece, val_m.brier
            best_thr                = val_m.threshold
            best_epoch              = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_type":       model_type,
                    "args":             vars(args),
                    "seed":             seed,
                    "best_auprc":       best_auprc,
                    "val_threshold":    val_m.threshold,
                    "val_precision":    val_m.precision,
                    "val_recall":       val_m.recall,
                    "val_f1":           val_m.f1,
                    "val_ece":          val_m.ece,
                    "val_brier":        val_m.brier,
                    "best_epoch":       epoch,
                },
                out_path,
            )
            print(f"    >> Saved  auprc={best_auprc:.4f}  "
                  f"p={best_p:.4f}  r={best_r:.4f}  f1={best_f1:.4f} "
                  f"ece={val_m.ece:.4f} brier={val_m.brier:.4f}")

    train_time_per_epoch = (time.time() - t_train_start) / max(args.epochs, 1)

    # Hydrate saved checkpoint with epoch-level metrics known only at end.
    if out_path.exists():
        ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
        ckpt["train_loss_final"]     = last_train_loss
        ckpt["train_time_per_epoch"] = train_time_per_epoch
        ckpt["epochs_completed"]     = args.epochs
        torch.save(ckpt, out_path)

    return TrainResult(
        model_type           = model_type,
        best_auprc           = best_auprc,
        precision            = best_p,
        recall               = best_r,
        f1                   = best_f1,
        ece                  = best_ece,
        brier                = best_brier,
        threshold            = best_thr,
        best_epoch           = best_epoch,
        train_loss_final     = last_train_loss,
        train_time_per_epoch = train_time_per_epoch,
        n_params             = n_params,
        seed                 = seed,
    )


# ---------------------------------------------------------------------------
# Multi-seed aggregation
# ---------------------------------------------------------------------------

@dataclass
class AggResult:
    model_type: str
    mean_auprc: float
    std_auprc:  float
    mean_f1:    float
    std_f1:     float
    n_params:   int
    n_seeds:    int


def aggregate(results: list[TrainResult]) -> AggResult:
    auprcs = [r.best_auprc for r in results]
    f1s    = [r.f1         for r in results]
    return AggResult(
        model_type = results[0].model_type,
        mean_auprc = statistics.mean(auprcs),
        std_auprc  = statistics.stdev(auprcs) if len(auprcs) > 1 else 0.0,
        mean_f1    = statistics.mean(f1s),
        std_f1     = statistics.stdev(f1s) if len(f1s) > 1 else 0.0,
        n_params   = results[0].n_params,
        n_seeds    = len(results),
    )


# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------

def print_table(agg_results: list[AggResult]) -> None:
    n_seeds = agg_results[0].n_seeds
    w = 80
    print("\n" + "=" * w)
    print(f"  QUANTUM-ONLY EXPERIMENT -- RESULTS  ({n_seeds} seed{'s' if n_seeds > 1 else ''})")
    print("=" * w)
    hdr = f"  {'Model':<12} {'AUPRC (mean+/-std)':>20} {'F1 (mean+/-std)':>20} {'Params':>10}"
    print(hdr)
    print(f"  {'-'*12} {'-'*20} {'-'*20} {'-'*10}")
    ranked = sorted(agg_results, key=lambda x: x.mean_auprc, reverse=True)
    for r in ranked:
        auprc_s = f"{r.mean_auprc:.4f}+/-{r.std_auprc:.4f}"
        f1_s    = f"{r.mean_f1:.4f}+/-{r.std_f1:.4f}"
        print(f"  {r.model_type:<12} {auprc_s:>20} {f1_s:>20} {r.n_params:>10,}")
    print("=" * w)

    if len(ranked) >= 2:
        best, second = ranked[0], ranked[1]
        delta = best.mean_auprc - second.mean_auprc
        print(f"\n  {best.model_type.upper()} leads by {delta:+.4f} AUPRC "
              f"over {second.model_type.upper()}")
        if n_seeds > 1:
            # Simple check: is the gap larger than the larger of the two stds?
            noise = max(best.std_auprc, second.std_auprc)
            if delta < noise:
                print(f"  (gap {delta:.4f} < noise {noise:.4f} -- not conclusive)")
            else:
                print(f"  (gap {delta:.4f} > noise {noise:.4f} -- likely real)")
        elif delta < 0.01:
            print("  (gap < 0.01 -- within typical seed variance, not conclusive)")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Quantum-only: freeze BERT, compare quantum vs classical models"
    )
    p.add_argument("--encoder",         default="distilbert-base-uncased")
    p.add_argument("--dataset-config",  default="toxicchat0124")
    p.add_argument("--epochs",          type=int,   default=10)
    p.add_argument("--batch-size",      type=int,   default=16)
    p.add_argument("--lr",              type=float, default=1e-3,
                   help="Learning rate (same for all models -- no BERT to fine-tune)")
    p.add_argument("--max-turns",       type=int,   default=1)
    p.add_argument("--max-tokens",      type=int,   default=128)
    p.add_argument("--proj-dim",        type=int,   default=32)
    p.add_argument("--hidden-dim",      type=int,   default=8,
                   help="Hidden dim for QLSTM and LSTM")
    p.add_argument("--n-qubits",        type=int,   default=8)
    p.add_argument("--q-layers",        type=int,   default=2,
                   help="Variational layers per QLSTM gate")
    p.add_argument("--q-depth",         type=int,   default=3,
                   help="Variational layers for standalone VQC / QNN")
    p.add_argument("--focal-gamma",     type=float, default=2.0)
    p.add_argument("--fbeta",           type=float, default=0.5)
    p.add_argument("--limit",           type=int,   default=None,
                   help="Cap training samples (None = full dataset)")
    p.add_argument("--seeds",           type=int,   default=1,
                   help="Number of random seeds to average over (seeds 0..N-1)")
    p.add_argument("--embed-cache-dir", default="runs/emb_cache")
    p.add_argument("--out-dir",         default="runs")
    p.add_argument("--n-uploads",        type=int,   default=4,
                   help="Batch upload rounds for qlstm-bu (default=4)")
    p.add_argument("--n-measure",        type=int,   default=2,
                   help="Qubits to measure in vqc-ancilla (default=2)")
    p.add_argument("--n-chunks",         type=int,   default=4,
                   help="Amplitude chunks for vqc-claqs; proj_dim=n_chunks*2^n_qubits (default=4)")
    p.add_argument("--noise-type",       default="none",
                   choices=["none", "depolarizing", "amplitude_damping", "bit_flip", "phase_flip"],
                   help="Quantum noise channel inserted after each variational layer (vqc-claqs only)")
    p.add_argument("--noise-p",          type=float, default=0.0,
                   help="Noise probability per gate (0 = noiseless)")
    p.add_argument("--ckpt-tag",         default="",
                   help="Extra tag inserted into checkpoint filename (e.g. 'p1e-2'); empty = baseline naming")
    p.add_argument("--model-type",      default="qlstm",
                   choices=["qlstm", "qlstm-bu", "lstm", "vqc", "qlstm-amp",
                            "vqc-amp", "vqc-ancilla", "qnn", "vqc-claqs",
                            "vqc-claqs-classical", "mlp", "linear"])
    p.add_argument("--run-all",  action="store_true",
                   help="Train QLSTM, LSTM, VQC (angle encoding) then print table")
    p.add_argument("--run-amp",  action="store_true",
                   help="Train qlstm-amp, vqc-amp, lstm then print table")
    p.add_argument("--run-full", action="store_true",
                   help="Full benchmark: QNN + VQC-AMP + QLSTM vs LSTM + MLP + LINEAR. "
                        "All models compressed to hidden_dim=n_qubits before classifier. "
                        "Intended for final paper results.")
    return p.parse_args()


def main() -> None:
    args    = parse_args()
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dim = 2 ** args.n_qubits

    print(f"Device: {device}")
    print(f"Settings: n_qubits={args.n_qubits}  q_layers={args.q_layers}  "
          f"q_depth={args.q_depth}  amp_dim={amp_dim}")
    print(f"          epochs={args.epochs}  batch={args.batch_size}  "
          f"lr={args.lr}  limit={args.limit}  seeds={args.seeds}")

    train_cache, val_cache = build_embedding_cache(
        encoder_name   = args.encoder,
        dataset_config = args.dataset_config,
        max_turns      = args.max_turns,
        max_tokens     = args.max_tokens,
        out_dir        = args.embed_cache_dir,
        limit          = args.limit,
        device_str     = str(device),
    )
    train_ds = EmbeddingDataset(train_cache)
    val_ds   = EmbeddingDataset(val_cache)

    n_pos = sum(train_ds.get_labels())
    n_neg = len(train_ds) - n_pos
    print(f"Train: {len(train_ds)} ({n_pos} pos / {n_neg} neg "
          f"pos_ratio={n_pos/len(train_ds):.1%})  Val: {len(val_ds)}")

    if args.run_full:
        # All models use proj_dim=2^n_qubits and output hidden_dim=n_qubits features
        # before the shared classifier — same bottleneck width for quantum and classical.
        # QLSTM-AMP excluded at n_qubits>=10 (its pre-linears become 5M+ params).
        args.proj_dim   = amp_dim
        args.hidden_dim = args.n_qubits
        if args.n_qubits >= 10:
            model_types = [
                "qnn", "vqc-amp", "vqc-ancilla",
                "qlstm-bu", "qlstm",
                "lstm", "mlp", "linear",
            ]
        else:
            model_types = [
                "qnn", "vqc-amp", "vqc-ancilla",
                "qlstm-amp", "qlstm-bu", "qlstm",
                "lstm", "mlp", "linear",
            ]
    elif args.run_amp:
        args.proj_dim = amp_dim
        model_types   = ["qlstm-amp", "vqc-amp", "lstm"]
    elif args.run_all:
        model_types = ["qlstm", "lstm", "vqc"]
    else:
        model_types = [args.model_type]

    seeds = list(range(args.seeds))

    # Collect per-seed results grouped by model type
    per_model: dict[str, list[TrainResult]] = {mt: [] for mt in model_types}
    for mt in model_types:
        for seed in seeds:
            result = train_one(args, mt, train_ds, val_ds, device, seed)
            per_model[mt].append(result)

    if len(model_types) > 1 or args.seeds > 1:
        agg = [aggregate(per_model[mt]) for mt in model_types]
        print_table(agg)


if __name__ == "__main__":
    main()
