from __future__ import annotations

import argparse
import statistics

import numpy as np
import pennylane as qml
import scipy.optimize
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .embed import EmbeddingDataset, build_embedding_cache
from .metrics import compute_metrics

N_QUBITS = 9
AMP_DIM  = 2 ** N_QUBITS   # 512


def _make_paper_circuit():
    """
    EfficientSU2 with full (all-to-all) CNOT entanglement — 1 repetition layer.
    Measures only qubit 0, returning a scalar per sample in [-1, 1].
    Circuit params: N_QUBITS * 2 = 18 (one RY + one RZ per qubit).
    """
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs: torch.Tensor, weights: torch.Tensor):
        # inputs:  [batch, 512] — normalised by AmplitudeEmbedding
        # weights: [N_QUBITS, 2]
        qml.AmplitudeEmbedding(inputs, wires=range(N_QUBITS), normalize=True)
        for q in range(N_QUBITS):
            qml.RY(weights[q, 0], wires=q)
            qml.RZ(weights[q, 1], wires=q)
        # Full entanglement: CNOT(i, j) for all i < j  (36 gates for 9 qubits)
        for i in range(N_QUBITS):
            for j in range(i + 1, N_QUBITS):
                qml.CNOT(wires=[i, j])
        return qml.expval(qml.PauliZ(0))

    return qml.qnn.TorchLayer(circuit, {"weights": (N_QUBITS, 2)})


class PaperCircuit(nn.Module):
    """
    Paper pipeline on ToxicChat:
      BERT [768] → fixed random projection [512] → MinMax → AmplitudeEmbedding
      → EfficientSU2 (full ent.) → qubit-0 expval → probability

    Only circuit weights (18 params) are optimised by COBYLA.
    Projection is fixed random Xavier to isolate the optimizer comparison.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(768, AMP_DIM, bias=False)
        nn.init.xavier_normal_(self.proj.weight)
        self.proj.weight.requires_grad_(False)
        self.qlayer = _make_paper_circuit()

    @torch.no_grad()
    def project_and_normalise(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, 1, 768] → [batch, 512] with MinMax per sample."""
        z = self.proj(x.squeeze(1))                    # [batch, 512]
        z_min = z.amin(dim=-1, keepdim=True)
        z_max = z.amax(dim=-1, keepdim=True)
        return (z - z_min) / (z_max - z_min + 1e-8)   # [0, 1] per sample

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: [batch, 512] pre-projected. Returns probability in [0, 1]."""
        ev = self.qlayer(z)         # [batch]  in [-1, 1]
        return (ev + 1.0) / 2.0    # [batch]  in [0, 1]

    def get_params(self) -> np.ndarray:
        return self.qlayer.weights.detach().cpu().numpy().flatten()

    def set_params(self, params: np.ndarray) -> None:
        with torch.no_grad():
            self.qlayer.weights.data.copy_(
                torch.as_tensor(params, dtype=torch.float32).reshape(self.qlayer.weights.shape)
            )

    def random_init(self) -> None:
        with torch.no_grad():
            self.qlayer.weights.data.uniform_(-np.pi, np.pi)


def cobyla_restart(
    model:    PaperCircuit,
    Z_train:  torch.Tensor,   # [N, 512] — pre-projected
    y_train:  torch.Tensor,   # [N]
    Z_val:    torch.Tensor,
    y_val:    torch.Tensor,
    max_iter: int,
) -> tuple[float, float]:
    """One restart: random init → COBYLA → return (F1, AUPRC) on val."""
    model.random_init()
    y_f = y_train.float()

    def objective(params: np.ndarray) -> float:
        model.set_params(params)
        with torch.no_grad():
            probs = model(Z_train).clamp(1e-7, 1 - 1e-7)
            return float(F.binary_cross_entropy(probs, y_f).item())

    scipy.optimize.minimize(
        objective,
        model.get_params(),
        method="COBYLA",
        options={"maxiter": max_iter, "rhobeg": 0.5},
    )

    with torch.no_grad():
        probs = model(Z_val).clamp(1e-7, 1 - 1e-7)
    m = compute_metrics(y_val.tolist(), probs.tolist(), beta=0.5)
    return m.f1, m.auprc


def main() -> None:
    p = argparse.ArgumentParser(
        description="Paper (Shahriyar et al.) architecture replication on ToxicChat"
    )
    p.add_argument("--encoder",         default="distilbert-base-uncased")
    p.add_argument("--dataset-config",  default="toxicchat0124")
    p.add_argument("--max-turns",       type=int, default=1)
    p.add_argument("--max-tokens",      type=int, default=128)
    p.add_argument("--limit",           type=int, default=512)
    p.add_argument("--n-restarts",      type=int, default=30,
                   help="Random circuit reinits (paper reports 30)")
    p.add_argument("--max-iter",        type=int, default=20,
                   help="COBYLA iterations per restart (paper uses 20)")
    p.add_argument("--embed-cache-dir", default="runs/emb_cache")
    args = p.parse_args()

    print(f"Paper architecture: {N_QUBITS} qubits | full entanglement "
          f"| COBYLA max_iter={args.max_iter} | {args.n_restarts} restarts")
    print(f"Projection: fixed random Xavier(768->{AMP_DIM}), MinMax normalised")
    print(f"Circuit params: {N_QUBITS * 2} (RY+RZ x {N_QUBITS} qubits)\n")

    train_cache, val_cache = build_embedding_cache(
        encoder_name   = args.encoder,
        dataset_config = args.dataset_config,
        max_turns      = args.max_turns,
        max_tokens     = args.max_tokens,
        out_dir        = args.embed_cache_dir,
        limit          = args.limit,
        device_str     = "cpu",
    )
    train_ds = EmbeddingDataset(train_cache)
    val_ds   = EmbeddingDataset(val_cache)

    # Load all data into tensors once (small enough to fit in RAM)
    train_loader = DataLoader(train_ds, batch_size=len(train_ds))
    val_loader   = DataLoader(val_ds,   batch_size=len(val_ds))
    train_batch  = next(iter(train_loader))
    val_batch    = next(iter(val_loader))
    X_train = train_batch["embedding"]   # [N, 1, 768]
    y_train = train_batch["label"]       # [N]
    X_val   = val_batch["embedding"]
    y_val   = val_batch["label"]

    n_pos = int(y_train.sum().item())
    n_neg = len(y_train) - n_pos
    print(f"Train: {len(train_ds)} ({n_pos} pos / {n_neg} neg)  Val: {len(val_ds)}\n")

    model = PaperCircuit()

    # Pre-project once — projection is fixed, so no need to redo each restart
    Z_train = model.project_and_normalise(X_train)
    Z_val   = model.project_and_normalise(X_val)

    f1s, auprcs = [], []
    for restart in range(1, args.n_restarts + 1):
        f1, auprc = cobyla_restart(model, Z_train, y_train, Z_val, y_val, args.max_iter)
        f1s.append(f1)
        auprcs.append(auprc)
        print(f"  restart {restart:2d}/{args.n_restarts}:  F1={f1:.4f}  AUPRC={auprc:.4f}")

    mean_f1    = statistics.mean(f1s)
    std_f1     = statistics.stdev(f1s)
    mean_auprc = statistics.mean(auprcs)
    std_auprc  = statistics.stdev(auprcs)

    w = 72
    print("\n" + "=" * w)
    print(f"  PAPER ARCHITECTURE  ({args.n_restarts} restarts x {args.max_iter} COBYLA iter)")
    print("=" * w)
    print(f"  F1-Score:  {mean_f1:.4f} +/- {std_f1:.4f}")
    print(f"  AUPRC:     {mean_auprc:.4f} +/- {std_auprc:.4f}")
    print()
    print("  Our approach (AdamW, 15 epochs, 3 seeds, 1024 samples):")
    print("    VQC-AMP:  AUPRC=0.8648 +/- 0.0062   F1=0.757 +/- 0.015")
    print("    QNN:      AUPRC=0.8630 +/- 0.0051   F1=0.733 +/- 0.050")
    print()
    print("  Paper (their data, Bangla SMS):  F1=0.721 +/- 0.008")
    print("=" * w)


if __name__ == "__main__":
    main()
