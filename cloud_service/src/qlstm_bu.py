"""
Batch Uploading QLSTM — Yu et al., IEEE Trans. Quantum Eng. 2024:
"""
from __future__ import annotations

import pennylane as qml
import torch
from torch import nn

from .qlstm import _make_device_and_diff


class QuantumGateBU(nn.Module):
    """
    Batch Uploading Quantum Gate (Yu et al., IEEE Trans. Quantum Eng. 2024).

    Input:  [batch, input_dim]
    Output: [batch, hidden_dim]

    Compresses input to n_uploads * n_qubits, then encodes each slice of
    n_qubits into the circuit sequentially with a variational layer between
    each upload. All n_uploads * n_qubits compressed features reach the circuit
    rather than just n_qubits, reducing information loss without adding qubits.
    """

    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int,
        n_qubits:   int = 8,
        n_uploads:  int = 4,
    ) -> None:
        super().__init__()
        self.n_qubits  = n_qubits
        self.n_uploads = n_uploads

        self.pre  = nn.Linear(input_dim, n_uploads * n_qubits)
        self.post = nn.Linear(n_qubits, hidden_dim)

        dev, diff_method = _make_device_and_diff(n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(inputs: torch.Tensor, weights: torch.Tensor):
            # inputs:  [batch, n_uploads * n_qubits] — tanh-scaled
            # weights: [n_uploads, n_qubits, 3]      — one SEL layer per upload round
            for u in range(n_uploads):
                for i in range(n_qubits):
                    qml.RY(inputs[..., u * n_qubits + i], wires=i)
                qml.templates.StronglyEntanglingLayers(
                    weights[u : u + 1], wires=range(n_qubits)
                )
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(
            circuit, {"weights": (n_uploads, n_qubits, 3)}
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x     = torch.tanh(self.pre(x))  # [batch, n_uploads * n_qubits]
        q_out = self.qlayer(x)           # [batch, n_qubits]
        return self.post(q_out)          # [batch, hidden_dim]


class QLSTMCellBU(nn.Module):
    """QLSTM cell with batch-upload gates (Yu et al. 2024)."""

    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int,
        n_qubits:   int = 8,
        n_uploads:  int = 4,
    ) -> None:
        super().__init__()
        combined_dim    = input_dim + hidden_dim
        self.hidden_dim = hidden_dim

        self.forget_gate    = QuantumGateBU(combined_dim, hidden_dim, n_qubits, n_uploads)
        self.input_gate     = QuantumGateBU(combined_dim, hidden_dim, n_qubits, n_uploads)
        self.candidate_gate = QuantumGateBU(combined_dim, hidden_dim, n_qubits, n_uploads)
        self.output_gate    = QuantumGateBU(combined_dim, hidden_dim, n_qubits, n_uploads)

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


class QLSTMBatchUpload(nn.Module):
    """
    Quantum LSTM with batch uploading (Yu et al., IEEE Trans. Quantum Eng. 2024).

    x:      [batch, seq_len, input_dim]
    return: [batch, hidden_dim]
    """

    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int,
        n_qubits:   int = 8,
        n_uploads:  int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cell = QLSTMCellBU(input_dim, hidden_dim, n_qubits, n_uploads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        device     = x.device
        h = torch.zeros(batch_size, self.hidden_dim, device=device)
        c = torch.zeros(batch_size, self.hidden_dim, device=device)
        for t in range(x.size(1)):
            h, c = self.cell(x[:, t, :], (h, c))
        return h
