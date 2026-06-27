from __future__ import annotations

import math

import torch
from torch import nn

from .simulator import (
    CDTYPE, StateSim, DensitySim, amplitude_embed, apply_1q, expvals_z,
    cnot_perm, ring_cnot_pairs, ry_mat, rot_mat,
)


class _WeightHolder(nn.Module):
    """Mimics qml.qnn.TorchLayer's parameter container (key: 'weights')."""

    def __init__(self, shape: tuple[int, ...]):
        super().__init__()
        # TorchLayer default init: U(0, 2*pi)
        self.weights = nn.Parameter(torch.rand(*shape) * 2 * math.pi)


# ---------------------------------------------------------------------------
# Circuit cores
# ---------------------------------------------------------------------------

class EffSU2CircuitT(nn.Module):
    """Amplitude embed -> [RY+RZ per qubit, ring CNOT] x q_depth -> <Z_q>.

    Exact equivalent of QNNBlock's circuit (and VQCBlockCLAQS's shared
    ansatz). weights: [q_depth, n_qubits, 2].
    With noise_p > 0 runs on the density-matrix simulator with a per-qubit
    depolarizing channel after every layer (= vqc_noisy semantics).
    """

    def __init__(self, n_qubits: int, q_depth: int,
                 noise_type: str = "none", noise_p: float = 0.0):
        super().__init__()
        self.n, self.q_depth = n_qubits, q_depth
        self.noise_p = float(noise_p) if noise_type == "depolarizing" else 0.0
        if noise_p > 0 and noise_type not in ("none", "depolarizing"):
            raise NotImplementedError(
                f"gpu_ready supports depolarizing noise only, got {noise_type!r}")
        self.qlayer = _WeightHolder((q_depth, n_qubits, 2))
        self.sv = StateSim(n_qubits)
        self.dm = DensitySim(n_qubits)

    def forward(self, x_unnorm: torch.Tensor) -> torch.Tensor:
        # x_unnorm: [B, 2^n] (pre-normalisation handled by caller or here L2)
        state = amplitude_embed(x_unnorm)
        w = self.qlayer.weights
        perm = cnot_perm(self.n, ring_cnot_pairs(self.n, 1), state.device)
        if self.noise_p > 0:
            rho = self.dm.from_state(state)
            for l in range(self.q_depth):
                U = self.sv.layer_unitary_su2(w[l])
                rho = self.dm.apply_unitary(rho, U)
                rho = self.dm.apply_perm(rho, perm)
                rho = self.dm.depolarize_all(rho, self.noise_p)
            return self.dm.expvals_z(rho)
        for l in range(self.q_depth):
            U = self.sv.layer_unitary_su2(w[l])
            state = self.sv.apply_unitary(state, U)
            state = self.sv.apply_perm(state, perm)
        return expvals_z(state, self.n)


class SELAmpCircuitT(nn.Module):
    """Amplitude embed -> StronglyEntanglingLayers(q_depth) -> <Z_q>.

    Exact equivalent of VQCBlockAmp: one SEL template call over all layers,
    so the CNOT range of layer l is (l % (n-1)) + 1. weights: [q_depth, n, 3].
    """

    def __init__(self, n_qubits: int, q_depth: int,
                 noise_type: str = "none", noise_p: float = 0.0):
        super().__init__()
        self.n, self.q_depth = n_qubits, q_depth
        self.noise_p = float(noise_p) if noise_type == "depolarizing" else 0.0
        self.qlayer = _WeightHolder((q_depth, n_qubits, 3))
        self.sv = StateSim(n_qubits)
        self.dm = DensitySim(n_qubits)

    def _range(self, l: int) -> int:
        return (l % (self.n - 1)) + 1 if self.n > 1 else 0

    def forward(self, x_unnorm: torch.Tensor) -> torch.Tensor:
        state = amplitude_embed(x_unnorm)
        w = self.qlayer.weights
        if self.noise_p > 0:
            rho = self.dm.from_state(state)
            for l in range(self.q_depth):
                U = self.sv.layer_unitary_rot(w[l])
                rho = self.dm.apply_unitary(rho, U)
                perm = cnot_perm(self.n, ring_cnot_pairs(self.n, self._range(l)), rho.device)
                rho = self.dm.apply_perm(rho, perm)
                rho = self.dm.depolarize_all(rho, self.noise_p)
            return self.dm.expvals_z(rho)
        for l in range(self.q_depth):
            U = self.sv.layer_unitary_rot(w[l])
            state = self.sv.apply_unitary(state, U)
            perm = cnot_perm(self.n, ring_cnot_pairs(self.n, self._range(l)), state.device)
            state = self.sv.apply_perm(state, perm)
        return expvals_z(state, self.n)


class AngleReuploadCircuitT(nn.Module):
    """[RY(x_q) per qubit -> SEL single layer] x q_depth -> <Z_q>.

    Exact equivalent of VQCBlock: SEL is invoked once per layer with a
    1-layer slice, so the CNOT range is always 1. weights: [q_depth, n, 3].
    Optional `entangle=False` removes all CNOTs (product-circuit ablation).
    """

    def __init__(self, n_qubits: int, q_depth: int, entangle: bool = True):
        super().__init__()
        self.n, self.q_depth, self.entangle = n_qubits, q_depth, entangle
        self.qlayer = _WeightHolder((q_depth, n_qubits, 3))
        self.sv = StateSim(n_qubits)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        # angles: [B, n_qubits] in (-1, 1)
        B = angles.shape[0]
        state = torch.zeros(B, 2 ** self.n, dtype=CDTYPE, device=angles.device)
        state[:, 0] = 1.0
        w = self.qlayer.weights
        perm = cnot_perm(self.n, ring_cnot_pairs(self.n, 1), angles.device)
        for l in range(self.q_depth):
            for q in range(self.n):                       # batched-angle RY
                state = apply_1q(state, ry_mat(angles[:, q]), q, self.n)
            U = self.sv.layer_unitary_rot(w[l])
            state = self.sv.apply_unitary(state, U)
            if self.entangle:
                state = self.sv.apply_perm(state, perm)
        return expvals_z(state, self.n)


# ---------------------------------------------------------------------------
# Heads with src/vqc.py interfaces
# ---------------------------------------------------------------------------

class QNNBlockT(nn.Module):
    """GPU equivalent of QNNBlock (+ QNNBlockNoisy when noise_p > 0)."""

    def __init__(self, n_qubits: int = 8, q_depth: int = 3,
                 noise_type: str = "none", noise_p: float = 0.0):
        super().__init__()
        self.circuit = EffSU2CircuitT(n_qubits, q_depth, noise_type, noise_p)
        self.qlayer = self.circuit.qlayer       # state-dict compatibility

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.circuit(x)


class VQCBlockAmpT(nn.Module):
    """GPU equivalent of VQCBlockAmp (+ noisy variant)."""

    def __init__(self, n_qubits: int = 8, q_depth: int = 3,
                 noise_type: str = "none", noise_p: float = 0.0):
        super().__init__()
        self.circuit = SELAmpCircuitT(n_qubits, q_depth, noise_type, noise_p)
        self.qlayer = self.circuit.qlayer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.circuit(x)


class VQCBlockT(nn.Module):
    """GPU equivalent of VQCBlock (angle encoding + data re-uploading)."""

    def __init__(self, n_qubits: int = 8, q_depth: int = 3, entangle: bool = True):
        super().__init__()
        self.circuit = AngleReuploadCircuitT(n_qubits, q_depth, entangle)
        self.qlayer = self.circuit.qlayer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.circuit(x)


class VQCBlockCLAQST(nn.Module):
    """GPU equivalent of VQCBlockCLAQS (+ noisy variant).

    Chunks are flattened into the batch dimension so the shared ansatz
    processes all n_chunks in a single simulator pass.
    """

    def __init__(self, n_qubits: int = 8, q_depth: int = 3, n_chunks: int = 4,
                 noise_type: str = "none", noise_p: float = 0.0):
        super().__init__()
        self.n_qubits, self.n_chunks = n_qubits, n_chunks
        self.chunk_size = 2 ** n_qubits
        self.circuit = EffSU2CircuitT(n_qubits, q_depth, noise_type, noise_p)
        self.qlayer = self.circuit.qlayer

    def _l1_normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        return x / x.abs().sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, n_chunks * chunk_size]
        B = x.shape[0]
        chunks = x.reshape(B, self.n_chunks, self.chunk_size)
        flat = self._l1_normalize(chunks).reshape(B * self.n_chunks, self.chunk_size)
        out = self.circuit(flat)                                  # [B*nc, n_qubits]
        return out.reshape(B, self.n_chunks, self.n_qubits).mean(dim=1)


class CLAQSClassicalBlock(nn.Module):
    """Matched in-slot control — verbatim copy of src/claqs_classical.py
    (pure torch, GPU-ready as-is)."""

    def __init__(self, n_qubits: int = 8, q_depth: int = 3, n_chunks: int = 4) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.q_depth = q_depth          # unused; signature parity
        self.n_chunks = n_chunks
        self.chunk_size = 2 ** n_qubits
        self.shared = nn.Linear(self.chunk_size, n_qubits)

    def _l1_normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        return x / x.abs().sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = x.split(self.chunk_size, dim=-1)
        out = torch.stack(
            [torch.tanh(self.shared(self._l1_normalize(c))) for c in chunks], dim=0
        )
        return out.mean(dim=0)
