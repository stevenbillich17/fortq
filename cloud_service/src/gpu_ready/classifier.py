from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .heads import (
    QNNBlockT, VQCBlockAmpT, VQCBlockT, VQCBlockCLAQST, CLAQSClassicalBlock,
)

GPU_MODEL_TYPES = (
    "qnn", "vqc-amp", "vqc", "vqc-claqs", "vqc-claqs-classical", "mlp", "linear",
)


class EmbeddingClassifierT(nn.Module):
    """Mirror of EmbeddingClassifier for the gpu_ready head set.

    The qlstm* variants are not ported (sequence heads; out of scope for the
    robustness study — see experiment_robust/TODO.md).
    """

    def __init__(
        self,
        bert_dim:   int = 768,
        proj_dim:   int = 32,
        hidden_dim: int = 8,
        n_qubits:   int = 8,
        q_depth:    int = 3,
        num_labels: int = 2,
        model_type: str = "vqc-claqs",
        n_chunks:   int = 4,
        noise_type: str = "none",
        noise_p:    float = 0.0,
        entangle:   bool = True,
        proj_mode:  str = "learned",
        proj_seed:  int | None = None,
    ) -> None:
        if model_type not in GPU_MODEL_TYPES:
            raise ValueError(f"model_type must be one of {GPU_MODEL_TYPES}")
        if proj_mode not in ("learned", "none", "frozen"):
            raise ValueError("proj_mode must be one of learned|none|frozen")
        super().__init__()
        self.model_type = model_type
        self.proj_mode = proj_mode

        amp_dim = 2 ** n_qubits
        if model_type in ("vqc-claqs", "vqc-claqs-classical"):
            eff_proj_dim = n_chunks * amp_dim
        elif model_type in ("qnn", "vqc-amp"):
            eff_proj_dim = amp_dim
        else:
            eff_proj_dim = proj_dim

        # --- projection (input adapter) -----------------------------------
        # learned : trainable Linear(bert->eff)+Tanh+Dropout, + LayerNorm (default).
        # none    : no adapter at all -- BERT is fed straight in, so it must
        #           already split exactly into n_chunks*2^q registers
        #           (e.g. 768 = 3*256). Zero pre-circuit parameters.
        # frozen  : same shape as `learned` but the Linear is a FIXED random
        #           Johnson-Lindenstrauss map (requires_grad=False); only the
        #           circuit/head learn. Tests whether the adapter must be
        #           *learned* or merely shape-matching.
        if proj_mode == "none":
            if bert_dim != eff_proj_dim:
                raise ValueError(
                    "proj_mode='none' needs bert_dim == n_chunks*2**n_qubits "
                    f"(got bert_dim={bert_dim}, eff_proj_dim={eff_proj_dim})")
            self.proj = nn.Identity()
            self.norm = nn.Identity()
        elif proj_mode == "frozen":
            lin = self._seeded_linear(bert_dim, eff_proj_dim, proj_seed)
            for p in lin.parameters():
                p.requires_grad_(False)
            self.proj = nn.Sequential(lin, nn.Tanh(), nn.Dropout(0.1))
            self.norm = nn.LayerNorm(eff_proj_dim)
        else:  # learned
            self.proj = nn.Sequential(
                nn.Linear(bert_dim, eff_proj_dim),
                nn.Tanh(),
                nn.Dropout(0.1),
            )
            self.norm = nn.LayerNorm(eff_proj_dim)

        if model_type == "vqc":
            self.vqc_pre = nn.Linear(eff_proj_dim, n_qubits)
            self.vqc = VQCBlockT(n_qubits, q_depth, entangle=entangle)
            clf_in = n_qubits
        elif model_type == "vqc-amp":
            self.vqc = VQCBlockAmpT(n_qubits, q_depth, noise_type, noise_p)
            clf_in = n_qubits
        elif model_type == "qnn":
            self.vqc = QNNBlockT(n_qubits, q_depth, noise_type, noise_p)
            clf_in = n_qubits
        elif model_type == "vqc-claqs":
            self.vqc = VQCBlockCLAQST(n_qubits, q_depth, n_chunks, noise_type, noise_p)
            clf_in = n_qubits
        elif model_type == "vqc-claqs-classical":
            self.vqc = CLAQSClassicalBlock(n_qubits, q_depth, n_chunks)
            clf_in = n_qubits
        elif model_type == "mlp":
            self.seq_model = nn.Sequential(
                nn.Linear(eff_proj_dim, eff_proj_dim // 4),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(eff_proj_dim // 4, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
            )
            clf_in = hidden_dim
        else:  # linear
            self.seq_model = nn.Linear(eff_proj_dim, hidden_dim)
            clf_in = hidden_dim

        self.classifier = nn.Sequential(
            nn.LayerNorm(clf_in),
            nn.Linear(clf_in, clf_in * 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(clf_in * 4, num_labels),
        )

    @staticmethod
    def _seeded_linear(in_f: int, out_f: int, seed: int | None) -> nn.Linear:
        """Linear with a deterministic (seed-fixed) random init, leaving the
        ambient torch RNG state untouched so downstream inits are unaffected."""
        if seed is None:
            return nn.Linear(in_f, out_f)
        state = torch.get_rng_state()
        try:
            torch.manual_seed(seed)
            lin = nn.Linear(in_f, out_f)
        finally:
            torch.set_rng_state(state)
        return lin

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        # embedding: [batch, turns, bert_dim]
        x = self.norm(self.proj(embedding))

        if self.model_type == "vqc":
            pooled = x.mean(dim=1)
            encoded = torch.tanh(self.vqc_pre(pooled))
            h = self.vqc(encoded)
        elif self.model_type in ("vqc-amp", "qnn", "vqc-claqs", "vqc-claqs-classical"):
            h = self.vqc(x.mean(dim=1))
        else:  # mlp / linear
            h = self.seq_model(x.mean(dim=1))

        return self.classifier(h)


# ---------------------------------------------------------------------------
# Sparse angle-encoding models (replication of run_sparse_proj.py)
# ---------------------------------------------------------------------------

class SparseProjection(nn.Module):
    """Verbatim port from experiment_angle_encoding/run_sparse_proj.py."""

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
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sel = x[:, self.idx]                                            # [B, out, k]
        out = (sel * self.weight.unsqueeze(0)).sum(dim=-1) + self.bias  # [B, out]
        return torch.tanh(out)


class AngleClassicalBlock(nn.Module):
    """q_depth stacked Linear(n->n)+tanh — verbatim port."""

    def __init__(self, n_qubits: int = 8, q_depth: int = 10) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(n_qubits, n_qubits) for _ in range(q_depth)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = torch.tanh(layer(h))
        return h


class SparseAngleClassifier(nn.Module):
    """Port of run_sparse_proj.py:SparseAngleClassifier on the GPU circuit.

    model_type: 'vqc-sparse' | 'classical-sparse' | 'classical-sparse-matched'
    (the last is a new ~capacity-matched control: 3 layers ≈ 216 params vs the
    circuit's 240, addressing the original study's capacity caveat).
    """

    def __init__(self, model_type: str, in_features: int = 768,
                 n_qubits: int = 8, q_depth: int = 10,
                 k_sparse: int = 48, proj_seed: int = 42,
                 entangle: bool = True, proj_kind: str = "sparse") -> None:
        super().__init__()
        self.model_type = model_type
        self.proj_kind = proj_kind
        # sparse : SparseProjection(in->n, k) -- the 392-param Johnson-Lindenstrauss
        #          map of the sparse angle row (only k weights/output trained).
        # dense  : Linear(in->n)+tanh -- the 6,152-param dense angle projection
        #          (tab:res "angle, dense"); tanh keeps the angles in (-1, 1).
        if proj_kind == "sparse":
            self.proj = SparseProjection(in_features, n_qubits, k_sparse, proj_seed)
        elif proj_kind == "dense":
            self.proj = nn.Sequential(nn.Linear(in_features, n_qubits), nn.Tanh())
        else:
            raise ValueError(f"proj_kind must be sparse|dense, got {proj_kind!r}")

        if model_type == "vqc-sparse":
            self.block = VQCBlockT(n_qubits, q_depth, entangle=entangle)
        elif model_type == "classical-sparse":
            self.block = AngleClassicalBlock(n_qubits, q_depth)
        elif model_type == "classical-sparse-matched":
            self.block = AngleClassicalBlock(n_qubits, q_depth=3)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.head = nn.Sequential(
            nn.LayerNorm(n_qubits),
            nn.Linear(n_qubits, n_qubits * 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(n_qubits * 4, 2),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        x = embedding.mean(dim=1)   # [B, d_enc]
        h = self.proj(x)
        h = self.block(h)
        return self.head(h)
