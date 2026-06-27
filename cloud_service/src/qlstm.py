from __future__ import annotations

import pennylane as qml
import torch
from torch import nn


def _make_device_and_diff(n_qubits: int) -> tuple:
    """
    Prefer lightning.qubit (C++ backend, 10-20x faster) with adjoint
    differentiation. Fall back to default.qubit + backprop if unavailable.
    """
    try:
        dev = qml.device("lightning.qubit", wires=n_qubits)
        return dev, "adjoint"
    except Exception:
        dev = qml.device("default.qubit", wires=n_qubits)
        return dev, "backprop"


def _make_amp_device(n_qubits: int) -> tuple:
    """
    Amplitude encoding always uses default.qubit + backprop.

    AmplitudeEmbedding (StatePrep) with adjoint diff on lightning.qubit
    produces NaN gradients in certain conditions. backprop through the
    statevector simulator is numerically stable for amplitude circuits.
    """
    dev = qml.device("default.qubit", wires=n_qubits)
    return dev, "backprop"


class QuantumGate(nn.Module):
    """
    A single quantum gate used inside QLSTMCell.

    Input shape:  [batch, input_dim]
    Output shape: [batch, hidden_dim]

    Design:
      x  -> Linear(input_dim -> n_qubits) -> tanh
          -> [RY encoding + StronglyEntanglingLayers] × q_layers  (data re-uploading)
          -> PauliZ measurements  [batch, n_qubits]
          -> Linear(n_qubits -> hidden_dim)

    Data re-uploading: the classical input is re-encoded before every
    variational layer, giving the circuit more expressive power without
    adding qubits.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_qubits: int = 4,
        q_layers: int = 1,
    ) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.q_layers = q_layers

        self.pre = nn.Linear(input_dim, n_qubits)
        self.post = nn.Linear(n_qubits, hidden_dim)

        dev, diff_method = _make_device_and_diff(n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            # Data re-uploading: re-encode the classical features at every
            # variational layer so the circuit sees the input throughout
            # the depth rather than only at the bottom.
            for layer in range(q_layers):
                for i in range(n_qubits):
                    qml.RY(inputs[..., i], wires=i)
                qml.templates.StronglyEntanglingLayers(
                    weights[layer : layer + 1], wires=range(n_qubits)
                )
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        # Weight shape: (q_layers, n_qubits, 3) — one set of Euler angles per
        # qubit per layer inside StronglyEntanglingLayers.
        weight_shapes = {"weights": (q_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Map to quantum feature space and encode
        x = torch.tanh(self.pre(x))        # [batch, n_qubits]
        q_out = self.qlayer(x)             # [batch, n_qubits]
        return self.post(q_out)            # [batch, hidden_dim]


class QLSTMCell(nn.Module):
    """
    One QLSTM time-step cell.  Each classical LSTM gate is replaced by a
    QuantumGate that uses a parameterised quantum circuit instead of a
    feed-forward layer.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_qubits: int = 4,
        q_layers: int = 1,
    ) -> None:
        super().__init__()
        combined_dim = input_dim + hidden_dim
        self.hidden_dim = hidden_dim

        self.forget_gate    = QuantumGate(combined_dim, hidden_dim, n_qubits, q_layers)
        self.input_gate     = QuantumGate(combined_dim, hidden_dim, n_qubits, q_layers)
        self.candidate_gate = QuantumGate(combined_dim, hidden_dim, n_qubits, q_layers)
        self.output_gate    = QuantumGate(combined_dim, hidden_dim, n_qubits, q_layers)

    def forward(
        self,
        x_t: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = state
        combined = torch.cat([x_t, h_prev], dim=-1)

        f_t = torch.sigmoid(self.forget_gate(combined))
        i_t = torch.sigmoid(self.input_gate(combined))
        g_t = torch.tanh(self.candidate_gate(combined))
        o_t = torch.sigmoid(self.output_gate(combined))

        c_t = f_t * c_prev + i_t * g_t
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t


class QLSTM(nn.Module):
    """
    Quantum LSTM: unrolls QLSTMCell over a sequence and returns the final
    hidden state.

    x:      [batch, seq_len, input_dim]
    return: [batch, hidden_dim]
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_qubits: int = 4,
        q_layers: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = QLSTMCell(input_dim, hidden_dim, n_qubits, q_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        device = x.device

        h = torch.zeros(batch_size, self.hidden_dim, device=device)
        c = torch.zeros(batch_size, self.hidden_dim, device=device)

        for t in range(x.size(1)):
            h, c = self.cell(x[:, t, :], (h, c))

        return h
