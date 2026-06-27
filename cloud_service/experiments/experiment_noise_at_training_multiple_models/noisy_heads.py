
from __future__ import annotations

import pennylane as qml
import torch
from torch import nn

_SUPPORTED_NOISE = ("none", "depolarizing", "amplitude_damping", "bit_flip", "phase_flip")


def _apply_noise(noise_type: str, p: float, n_qubits: int) -> None:
    if p <= 0 or noise_type == "none":
        return
    if noise_type == "depolarizing":
        for q in range(n_qubits):
            qml.DepolarizingChannel(p, wires=q)
    elif noise_type == "amplitude_damping":
        for q in range(n_qubits):
            qml.AmplitudeDamping(p, wires=q)
    elif noise_type == "bit_flip":
        for q in range(n_qubits):
            qml.BitFlip(p, wires=q)
    elif noise_type == "phase_flip":
        for q in range(n_qubits):
            qml.PhaseFlip(p, wires=q)
    else:
        raise ValueError(f"noise_type must be one of {_SUPPORTED_NOISE}, got {noise_type!r}")


class QNNBlockNoisy(nn.Module):
    """
    Noise-augmented QNN matching the paper's EfficientSU2 ansatz (RY+RZ + ring CNOT).
    Identical to src/vqc.py::QNNBlock but on default.mixed with per-layer noise.

    Input  : [batch, 2^n_qubits]   (amplitude-encoded, L2-normalised)
    Output : [batch, n_qubits]     (Pauli-Z expectation values)
    """

    def __init__(
        self,
        n_qubits:   int   = 8,
        q_depth:    int   = 8,
        noise_type: str   = "depolarizing",
        noise_p:    float = 0.0,
    ) -> None:
        super().__init__()
        if noise_type not in _SUPPORTED_NOISE:
            raise ValueError(f"noise_type must be one of {_SUPPORTED_NOISE}")
        self.n_qubits = n_qubits
        self.q_depth = q_depth
        self.noise_type = noise_type
        self.noise_p = float(noise_p)

        dev = qml.device("default.mixed", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)
            for layer in range(q_depth):
                for q in range(n_qubits):
                    qml.RY(weights[layer, q, 0], wires=q)
                    qml.RZ(weights[layer, q, 1], wires=q)
                for q in range(n_qubits):
                    qml.CNOT(wires=[q, (q + 1) % n_qubits])
                _apply_noise(noise_type, self.noise_p, n_qubits)
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(circuit, {"weights": (q_depth, n_qubits, 2)})

    def set_noise_p(self, p: float) -> None:
        self.noise_p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.qlayer(x)


class VQCBlockAmpNoisy(nn.Module):
    """
    Noise-augmented amplitude VQC with StronglyEntanglingLayers.
    Mirrors src/vqc.py::VQCBlockAmp but on default.mixed.

    StronglyEntanglingLayers uses three rotation gates per qubit per layer
    (RX, RY, RZ) plus general CNOT entangling pattern — slightly more gates
    than EfficientSU2 and therefore a slightly higher noise accumulation rate.

    Input  : [batch, 2^n_qubits]
    Output : [batch, n_qubits]
    """

    def __init__(
        self,
        n_qubits:   int   = 8,
        q_depth:    int   = 8,
        noise_type: str   = "depolarizing",
        noise_p:    float = 0.0,
    ) -> None:
        super().__init__()
        if noise_type not in _SUPPORTED_NOISE:
            raise ValueError(f"noise_type must be one of {_SUPPORTED_NOISE}")
        self.n_qubits = n_qubits
        self.q_depth = q_depth
        self.noise_type = noise_type
        self.noise_p = float(noise_p)

        dev = qml.device("default.mixed", wires=n_qubits)
        weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=q_depth, n_wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)
            for layer in range(q_depth):
                qml.StronglyEntanglingLayers(
                    weights[layer:layer+1], wires=range(n_qubits)
                )
                _apply_noise(noise_type, self.noise_p, n_qubits)
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(circuit, {"weights": weight_shape})

    def set_noise_p(self, p: float) -> None:
        self.noise_p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.qlayer(x)
