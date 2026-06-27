from __future__ import annotations

import pennylane as qml
import torch
from torch import nn

from .qlstm import _make_device_and_diff, _make_amp_device


class VQCBlock(nn.Module):
    """
    Variational Quantum Circuit with data re-uploading.

    Applies (RY angle encoding → StronglyEntanglingLayers) q_depth times.
    Re-uploading the input at every layer gives the circuit more expressive
    power without adding qubits.

    Quantum parameters: q_depth × n_qubits × 3

    Input:  [batch, n_qubits]  — pre-linearly encoded features in [-1, 1]
    Output: [batch, n_qubits]  — Pauli-Z expectation values in [-1, 1]
    """

    def __init__(self, n_qubits: int = 8, q_depth: int = 3) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.q_depth  = q_depth

        dev, diff_method = _make_device_and_diff(n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            for layer in range(q_depth):
                for i in range(n_qubits):
                    qml.RY(inputs[..., i], wires=i)
                qml.templates.StronglyEntanglingLayers(
                    weights[layer : layer + 1], wires=range(n_qubits)
                )
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(
            circuit, {"weights": (q_depth, n_qubits, 3)}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, n_qubits] — already encoded to qubit angles
        return self.qlayer(x)   # [batch, n_qubits]


class VQCBlockAmp(nn.Module):
    """
    VQC with amplitude encoding.

    Encodes 2^n_qubits classical features into n_qubits qubits simultaneously.
    No data re-uploading — amplitude encoding already loads the full feature
    vector into the quantum state in one shot.

    Quantum parameters: q_depth * n_qubits * 3  (same as VQCBlock)

    Input:  [batch, 2^n_qubits]  — must be L2-normalised to unit norm
    Output: [batch, n_qubits]    — Pauli-Z expectation values
    """

    def __init__(self, n_qubits: int = 8, q_depth: int = 3) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.q_depth  = q_depth

        dev, diff_method = _make_amp_device(n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            # inputs: [batch, 2^n_qubits], pre-normalised
            # normalize=True as safety net for floating-point drift
            qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)
            qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(
            circuit, {"weights": (q_depth, n_qubits, 3)}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, 2^n_qubits] — normalise robustly before encoding
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        norm = x.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        x = x / norm
        return self.qlayer(x)   # [batch, n_qubits]


class QNNBlock(nn.Module):
    """
    Quantum Neural Network matching the paper's EfficientSU2 ansatz.

    Circuit: AmplitudeEmbedding -> [RY+RZ per qubit, ring CNOT] x q_depth

    Ring entanglement: CNOT(q, (q+1) mod n_qubits) — same as the paper's
    Ecircular. Combines with RY+RZ per-qubit rotations (EfficientSU2 style).

    Quantum parameters: q_depth * n_qubits * 2  (vs 3 for StronglyEntanglingLayers)

    Input:  [batch, 2^n_qubits]  — must be L2-normalised
    Output: [batch, n_qubits]    — Pauli-Z expectation values
    """

    def __init__(self, n_qubits: int = 8, q_depth: int = 3) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.q_depth  = q_depth

        dev, diff_method = _make_amp_device(n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)
            for layer in range(q_depth):
                # RY then RZ on every qubit
                for q in range(n_qubits):
                    qml.RY(weights[layer, q, 0], wires=q)
                    qml.RZ(weights[layer, q, 1], wires=q)
                # Ring CNOT entanglement: Ecircular from the paper
                for q in range(n_qubits):
                    qml.CNOT(wires=[q, (q + 1) % n_qubits])
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(
            circuit, {"weights": (q_depth, n_qubits, 2)}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        norm = x.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        x = x / norm
        return self.qlayer(x)   # [batch, n_qubits]


class VQCBlockCLAQS(nn.Module):
    """
    CLAQS-inspired VQC with shared-ansatz chunk processing.

    Splits the input into n_chunks of 2^n_qubits features each and applies the
    SAME variational circuit (shared weights) to every chunk via amplitude
    encoding, then averages PauliZ expectation values across chunks.

    Key CLAQS ideas applied:
      - Shared ansatz: one weight tensor reused across all n_chunks (compact)
      - L1 normalization per chunk before AmplitudeEmbedding (stability trick)
      - EfficientSU2 ansatz: RY+RZ per qubit + ring CNOT (2 params/qubit/layer)

    Default: n_qubits=8, n_chunks=4 → processes a 1024-dim projection in four
    256-dim chunks, matching the input width of our main benchmark models while
    using 2× fewer circuit qubits (8 vs 10).

    Quantum parameters: q_depth × n_qubits × 2  (shared across all chunks)
    Input:  [batch, n_chunks * 2^n_qubits]
    Output: [batch, n_qubits]  — mean across chunks
    """

    def __init__(self, n_qubits: int = 8, q_depth: int = 3, n_chunks: int = 4) -> None:
        super().__init__()
        self.n_qubits   = n_qubits
        self.q_depth    = q_depth
        self.n_chunks   = n_chunks
        self.chunk_size = 2 ** n_qubits

        dev, diff_method = _make_amp_device(n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            # inputs: [batch, 2^n_qubits] — L1-pre-normalised chunk
            # AmplitudeEmbedding normalises to L2=1 as a safety net
            qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)
            for layer in range(q_depth):
                for q in range(n_qubits):
                    qml.RY(weights[layer, q, 0], wires=q)
                    qml.RZ(weights[layer, q, 1], wires=q)
                for q in range(n_qubits):
                    qml.CNOT(wires=[q, (q + 1) % n_qubits])
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(circuit, {"weights": (q_depth, n_qubits, 2)})

    def _l1_normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        return x / x.abs().sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, n_chunks * chunk_size]
        chunks = x.split(self.chunk_size, dim=-1)   # list of n_chunks × [batch, chunk_size]
        out = torch.stack(
            [self.qlayer(self._l1_normalize(c)) for c in chunks], dim=0
        )                                            # [n_chunks, batch, n_qubits]
        return out.mean(dim=0)                       # [batch, n_qubits]


class VQCAncilla(nn.Module):
    """
    VQC with amplitude encoding measuring only n_measure qubits out of n_qubits.

    Inspired by Buonaiuto et al. (QUASAR '24): "Quantum Transfer Learning for
    Sentiment Analysis: an experiment on an Italian corpus". Uses all n_qubits for
    computation (the rest act as ancillae) but measures only n_measure=2 for binary
    classification. BasicEntanglerLayers (1 rotation per qubit + ring CNOT) is
    simpler than StronglyEntanglingLayers, reducing barren plateau risk when
    training data is limited.

    Quantum parameters: q_depth * n_qubits  (vs q_depth * n_qubits * 3 for SEL)

    Input:  [batch, 2^n_qubits]  — must be L2-normalised
    Output: [batch, n_measure]   — Pauli-Z expectation values on first n_measure qubits
    """

    def __init__(
        self,
        n_qubits:  int = 10,
        q_depth:   int = 6,
        n_measure: int = 2,
    ) -> None:
        super().__init__()
        self.n_qubits  = n_qubits
        self.q_depth   = q_depth
        self.n_measure = n_measure

        dev, diff_method = _make_amp_device(n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            # inputs:  [batch, 2^n_qubits], normalised
            # weights: [q_depth, n_qubits]
            qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)
            qml.templates.BasicEntanglerLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_measure)]

        self.qlayer = qml.qnn.TorchLayer(
            circuit, {"weights": (q_depth, n_qubits)}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        norm = x.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        x = x / norm
        return self.qlayer(x)   # [batch, n_measure]
