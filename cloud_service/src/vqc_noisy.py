from __future__ import annotations

import pennylane as qml
import torch
from torch import nn


_SUPPORTED_NOISE = ("none", "depolarizing", "amplitude_damping", "bit_flip", "phase_flip")


def _apply_noise(noise_type: str, p: float, n_qubits: int) -> None:
    """Apply per-qubit noise channels. Caller is responsible for being inside a QNode."""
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
        raise ValueError(
            f"noise_type must be one of {_SUPPORTED_NOISE}, got {noise_type!r}"
        )


class VQCBlockCLAQSNoisy(nn.Module):
    """
    Noise-augmented CLAQS VQC.

    Identical structure to VQCBlockCLAQS in src/vqc.py except for the noise
    channels inserted after each variational layer.

    Args
    ----
    n_qubits   : qubits per chunk circuit (default 8)
    q_depth    : number of variational layers (default 3)
    n_chunks   : number of amplitude chunks to share the ansatz across (default 4)
    noise_type : one of _SUPPORTED_NOISE
    noise_p    : noise parameter (probability for depolarizing/bit-flip/phase-flip,
                 damping prob for amplitude-damping); 0 disables noise entirely.

    Input  : [batch, n_chunks * 2^n_qubits]
    Output : [batch, n_qubits]  -- mean PauliZ expectation across chunks
    """

    def __init__(
        self,
        n_qubits:   int   = 8,
        q_depth:    int   = 3,
        n_chunks:   int   = 4,
        noise_type: str   = "depolarizing",
        noise_p:    float = 0.0,
    ) -> None:
        super().__init__()
        if noise_type not in _SUPPORTED_NOISE:
            raise ValueError(
                f"noise_type must be one of {_SUPPORTED_NOISE}, got {noise_type!r}"
            )
        self.n_qubits   = n_qubits
        self.q_depth    = q_depth
        self.n_chunks   = n_chunks
        self.chunk_size = 2 ** n_qubits
        self.noise_type = noise_type
        self.noise_p    = float(noise_p)

        dev = qml.device("default.mixed", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            # inputs: [batch, 2^n_qubits] — L1-pre-normalised chunk
            # AmplitudeEmbedding normalises to L2=1 as a safety net
            qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)
            for layer in range(q_depth):
                # RY+RZ per qubit, then ring CNOT (EfficientSU2)
                for q in range(n_qubits):
                    qml.RY(weights[layer, q, 0], wires=q)
                    qml.RZ(weights[layer, q, 1], wires=q)
                for q in range(n_qubits):
                    qml.CNOT(wires=[q, (q + 1) % n_qubits])
                # Noise inserted *after* each layer (post-entangler)
                _apply_noise(noise_type, self.noise_p, n_qubits)
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(circuit, {"weights": (q_depth, n_qubits, 2)})

    def _l1_normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        return x / x.abs().sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def set_noise_p(self, p: float) -> None:
        """
        Mutate the noise level in-place after construction.

        Useful for Experiment 2 (inference-time noise sweep): load a checkpoint
        trained at p=0, then evaluate at multiple eval_p values without
        rebuilding the model / QNode.
        """
        self.noise_p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, n_chunks * chunk_size]
        chunks = x.split(self.chunk_size, dim=-1)   # list of n_chunks × [batch, chunk_size]
        out = torch.stack(
            [self.qlayer(self._l1_normalize(c)) for c in chunks], dim=0
        )                                            # [n_chunks, batch, n_qubits]
        return out.mean(dim=0)                       # [batch, n_qubits]


class QNNBlockNoisy(nn.Module):
    """
    Noise-augmented QNN — EfficientSU2 ansatz (RY+RZ + ring CNOT) on default.mixed.
    Mirrors src/vqc.py::QNNBlock but injects per-layer depolarizing (or other) noise.

    Input  : [batch, 2^n_qubits]   (amplitude-encoded, L2-normalised by projection)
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
        self.n_qubits   = n_qubits
        self.q_depth    = q_depth
        self.noise_type = noise_type
        self.noise_p    = float(noise_p)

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
    Noise-augmented amplitude VQC with StronglyEntanglingLayers on default.mixed.
    Mirrors src/vqc.py::VQCBlockAmp but injects per-layer noise.

    StronglyEntanglingLayers uses 3 rotations per qubit per layer (vs 2 for
    EfficientSU2), so noise accumulates slightly faster than QNNBlockNoisy.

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
        self.n_qubits   = n_qubits
        self.q_depth    = q_depth
        self.noise_type = noise_type
        self.noise_p    = float(noise_p)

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
