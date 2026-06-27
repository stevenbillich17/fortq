from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from .data import load_toxicchat
from .metrics import compute_metrics
from .model import BertQLSTMClassifier


# ---------------------------------------------------------------------------
# Focal loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al. 2017) with optional per-class weights.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    gamma=0  → equivalent to weighted cross-entropy
    gamma=2  → standard focal loss; down-weights easy (well-classified)
               examples and focuses training on hard, ambiguous ones.
               This pushes the model to output higher-confidence probabilities
               for the positive class, which in turn raises precision.
    """

    def __init__(self, weight: torch.Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Per-sample CE; includes class weights via self.weight.
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        # p_t = probability assigned to the TRUE class = exp(-CE).
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--encoder",        default="distilbert-base-uncased")
    p.add_argument("--dataset-config", default="toxicchat0124",
                   help="HuggingFace config name for lmsys/toxic-chat")
    p.add_argument("--epochs",         type=int,   default=10)
    p.add_argument("--batch-size",     type=int,   default=8)
    # Two learning rates: slow fine-tune for BERT, fast init for quantum stack.
    p.add_argument("--lr",             type=float, default=2e-5,
                   help="LR for the BERT encoder (fine-tuning)")
    p.add_argument("--q-lr",           type=float, default=1e-3,
                   help="LR for projection, QLSTM, and classifier (trained from scratch)")
    p.add_argument("--max-turns",      type=int,   default=1)
    p.add_argument("--max-tokens",     type=int,   default=128)
    p.add_argument("--proj-dim",       type=int,   default=64)
    p.add_argument("--hidden-dim",     type=int,   default=16)
    p.add_argument("--n-qubits",       type=int,   default=8)
    p.add_argument("--q-layers",       type=int,   default=2)
    # Focal loss: gamma=0 disables focusing (plain weighted CE).
    p.add_argument("--focal-gamma",    type=float, default=2.0,
                   help="Focal loss gamma (0 = standard cross-entropy, 2 = standard focal)")
    # F-beta threshold selection: beta<1 favours precision over recall.
    p.add_argument("--fbeta",          type=float, default=0.5,
                   help="Beta for F-beta threshold search (0.5 = precision-favoured)")
    p.add_argument("--limit",          type=int,   default=None,
                   help="Cap on training samples (None = use all)")
    p.add_argument("--freeze-bert",    action="store_true")
    p.add_argument("--model-type",     default="qlstm",
                   choices=["qlstm", "frozen-qlstm", "lstm", "pool"],
                   help="Sequence model to use (qlstm | frozen-qlstm | lstm | pool)")
    p.add_argument("--out",            default="runs/bert_qlstm.pt")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sampler(labels: list[int]) -> WeightedRandomSampler:
    """Up-sample the minority class so each mini-batch is ~balanced."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        weights = [1.0] * len(labels)
    else:
        w_pos = n_neg / n_pos
        weights = [w_pos if l == 1 else 1.0 for l in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def _class_weights(labels: list[int], device: torch.device) -> torch.Tensor:
    """Inverse-frequency weights [w_neg, w_pos]."""
    n_total = len(labels)
    n_pos   = sum(labels)
    n_neg   = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return torch.ones(2, device=device)
    return torch.tensor(
        [n_total / (2.0 * n_neg), n_total / (2.0 * n_pos)], device=device
    )


# ---------------------------------------------------------------------------
# Training / evaluation loop
# ---------------------------------------------------------------------------

def run_epoch(
    model: BertQLSTMClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    device: torch.device,
    train: bool,
    fbeta: float = 0.5,
) -> tuple[float, object]:
    model.train(train)

    total_loss = 0.0
    labels_all: list[int]   = []
    probs_all:  list[float] = []

    for batch in tqdm(loader, leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        with torch.set_grad_enabled(train):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss   = criterion(logits, labels)

            if train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        total_loss += float(loss.item()) * labels.size(0)
        probs = torch.softmax(logits.detach(), dim=-1)[:, 1]
        labels_all.extend(labels.detach().cpu().tolist())
        probs_all.extend(probs.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    metrics  = compute_metrics(labels_all, probs_all, beta=fbeta)
    return avg_loss, metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    train_ds, val_ds = load_toxicchat(
        tokenizer_name  = args.encoder,
        max_turns       = args.max_turns,
        max_tokens      = args.max_tokens,
        limit           = args.limit,
        dataset_config  = args.dataset_config,
    )

    train_labels = train_ds.get_labels()
    n_pos        = sum(train_labels)
    n_neg        = len(train_labels) - n_pos

    print(f"Device:     {device}")
    print(f"Train size: {len(train_ds)}  ({n_pos} pos / {n_neg} neg,  "
          f"pos_ratio={n_pos/len(train_labels):.1%})")
    print(f"Val size:   {len(val_ds)}")

    sampler      = _make_sampler(train_labels)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = BertQLSTMClassifier(
        encoder_name = args.encoder,
        proj_dim     = args.proj_dim,
        hidden_dim   = args.hidden_dim,
        n_qubits     = args.n_qubits,
        q_layers     = args.q_layers,
        freeze_bert  = args.freeze_bert,
        model_type   = args.model_type,
    ).to(device)

    # Count trainable parameters for transparency.
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model type: {args.model_type}  |  Trainable params: {n_trainable:,}")
    print(f"Qubits: {args.n_qubits}  |  Q-layers: {args.q_layers}  "
          f"|  Focal gamma: {args.focal_gamma}  |  F-beta: {args.fbeta}")

    # ------------------------------------------------------------------
    # Optimiser — two learning-rate groups
    # ------------------------------------------------------------------
    bert_param_ids = {id(p) for p in model.encoder.parameters()}
    bert_params    = [p for p in model.encoder.parameters()    if p.requires_grad]
    other_params   = [p for p in model.parameters()
                      if id(p) not in bert_param_ids and p.requires_grad]

    param_groups: list[dict] = []
    if bert_params:
        param_groups.append({"params": bert_params,  "lr": args.lr})
    if other_params:
        param_groups.append({"params": other_params, "lr": args.q_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-7
    )

    # ------------------------------------------------------------------
    # Loss — focal loss with inverse-frequency class weights
    # ------------------------------------------------------------------
    cw        = _class_weights(train_labels, device)
    criterion = FocalLoss(weight=cw, gamma=args.focal_gamma)
    print(f"Class weights: neg={cw[0]:.3f}  pos={cw[1]:.3f}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_auprc = -1.0
    out_path   = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_m = run_epoch(
            model, train_loader, optimizer, criterion, device,
            train=True, fbeta=args.fbeta,
        )
        val_loss, val_m = run_epoch(
            model, val_loader, None, criterion, device,
            train=False, fbeta=args.fbeta,
        )
        scheduler.step()

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss={train_loss:.4f} f1={train_m.f1:.4f} "
            f"p={train_m.precision:.4f} r={train_m.recall:.4f} (thr={train_m.threshold:.2f}) | "
            f"val loss={val_loss:.4f} "
            f"p={val_m.precision:.4f} r={val_m.recall:.4f} "
            f"f1={val_m.f1:.4f} auprc={val_m.auprc:.4f} (thr={val_m.threshold:.2f})"
        )

        if val_m.auprc > best_auprc:
            best_auprc = val_m.auprc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args":             vars(args),
                    "best_auprc":       best_auprc,
                    "val_threshold":    val_m.threshold,
                    "val_precision":    val_m.precision,
                    "val_recall":       val_m.recall,
                    "val_f1":           val_m.f1,
                },
                out_path,
            )
            print(f"  >> Saved (auprc={best_auprc:.4f}  "
                  f"p={val_m.precision:.4f}  r={val_m.recall:.4f}  "
                  f"f1={val_m.f1:.4f})")


if __name__ == "__main__":
    main()
