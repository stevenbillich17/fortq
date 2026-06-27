from __future__ import annotations

import torch
import torch.nn.functional as F
import pennylane as qml
from torch import nn

from .qlstm import _make_amp_device


class QuantumGateAmp(nn.Module):
    """
    Quantum LSTM gate using amplitude encoding.

    Input:  [batch, input_dim]
    Output: [batch, hidden_dim]

    Pipeline:
      Linear(input_dim -> 2^n_qubits) -> L2-normalise
      -> AmplitudeEmbedding(n_qubits) -> StronglyEntanglingLayers
      -> PauliZ measurements -> Linear(n_qubits -> hidden_dim)
    """

    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int,
        n_qubits:   int = 8,
        q_layers:   int = 2,
    ) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        amp_dim = 2 ** n_qubits

        self.pre  = nn.Linear(input_dim, amp_dim)
        self.post = nn.Linear(n_qubits, hidden_dim)

        dev, diff_method = _make_amp_device(n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            # inputs: [batch, 2^n_qubits], L2-normalised to unit norm
            # normalize=True as a safety net in case of residual floating-point drift
            qml.AmplitudeEmbedding(inputs, wires=range(n_qubits), normalize=True)
            qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(circuit, {"weights": (q_layers, n_qubits, 3)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)                                                # [batch, 2^n_qubits]
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)    # guard against NaN weights
        norm = x.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        x = x / norm                                                   # unit norm
        q_out = self.qlayer(x)                                        # [batch, n_qubits]
        return self.post(q_out)                                        # [batch, hidden_dim]


class QLSTMCellAmp(nn.Module):
    """QLSTM cell where every gate uses amplitude-encoded quantum circuits."""

    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int,
        n_qubits:   int = 8,
        q_layers:   int = 2,
    ) -> None:
        super().__init__()
        combined_dim    = input_dim + hidden_dim
        self.hidden_dim = hidden_dim

        self.forget_gate    = QuantumGateAmp(combined_dim, hidden_dim, n_qubits, q_layers)
        self.input_gate     = QuantumGateAmp(combined_dim, hidden_dim, n_qubits, q_layers)
        self.candidate_gate = QuantumGateAmp(combined_dim, hidden_dim, n_qubits, q_layers)
        self.output_gate    = QuantumGateAmp(combined_dim, hidden_dim, n_qubits, q_layers)

    def forward(
        self,
        x_t:   torch.Tensor,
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


class QLSTMAmp(nn.Module):
    """
    Quantum LSTM with amplitude encoding.

    x:      [batch, seq_len, input_dim]
    return: [batch, hidden_dim]
    """

    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int,
        n_qubits:   int = 8,
        q_layers:   int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = QLSTMCellAmp(input_dim, hidden_dim, n_qubits, q_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        device     = x.device
        h = torch.zeros(batch_size, self.hidden_dim, device=device)
        c = torch.zeros(batch_size, self.hidden_dim, device=device)
        for t in range(x.size(1)):
            h, c = self.cell(x[:, t, :], (h, c))
        return h
