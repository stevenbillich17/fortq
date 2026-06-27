from __future__ import annotations

import torch
from torch import nn


class CLAQSClassicalBlock(nn.Module):
    """
    Classical drop-in replacement for VQCBlockCLAQS.

    Structurally identical to VQCBlockCLAQS except the per-chunk quantum
    circuit (amplitude-encode -> EfficientSU2 -> mean PauliZ) is replaced by a
    single shared `Linear(2^n_qubits -> n_qubits)` followed by `tanh`. The
    `tanh` keeps the output in [-1, 1] so the downstream classifier sees the
    same value range it would from PauliZ expectations (LayerNorm/scale regime
    held constant).

    Args mirror VQCBlockCLAQS so it can be constructed from the same config.
    `q_depth` is accepted and ignored (no variational layers in the classical
    block) to keep the constructor signature interchangeable.

    Input  : [batch, n_chunks * 2^n_qubits]
    Output : [batch, n_qubits]   -- mean across chunks, in [-1, 1]
    """

    def __init__(self, n_qubits: int = 8, q_depth: int = 3, n_chunks: int = 4) -> None:
        super().__init__()
        self.n_qubits   = n_qubits
        self.q_depth    = q_depth          # unused; kept for signature parity
        self.n_chunks   = n_chunks
        self.chunk_size = 2 ** n_qubits
        # Shared across all chunks, exactly like the shared CLAQS ansatz.
        self.shared = nn.Linear(self.chunk_size, n_qubits)

    def _l1_normalize(self, x: torch.Tensor) -> torch.Tensor:
        # Identical preprocessing to VQCBlockCLAQS so the only difference
        # between control and treatment is "linear map" vs "quantum circuit".
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        return x / x.abs().sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, n_chunks * chunk_size]
        chunks = x.split(self.chunk_size, dim=-1)   # n_chunks × [batch, chunk_size]
        out = torch.stack(
            [torch.tanh(self.shared(self._l1_normalize(c))) for c in chunks],
            dim=0,
        )                                            # [n_chunks, batch, n_qubits]
        return out.mean(dim=0)                       # [batch, n_qubits]
