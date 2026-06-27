from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .qlstm     import QLSTM
from .qlstm_amp import QLSTMAmp
from .qlstm_bu  import QLSTMBatchUpload
from .vqc       import VQCBlock, VQCBlockAmp, QNNBlock, VQCAncilla, VQCBlockCLAQS
from .vqc_noisy import VQCBlockCLAQSNoisy, QNNBlockNoisy, VQCBlockAmpNoisy
from .claqs_classical import CLAQSClassicalBlock

EMB_MODEL_TYPES = (
    "qlstm", "qlstm-bu", "lstm", "vqc",
    "qlstm-amp", "vqc-amp", "vqc-ancilla", "qnn",
    "vqc-claqs", "vqc-claqs-classical",
    "mlp", "linear",
)


class EmbeddingClassifier(nn.Module):
    """
    Classifier that operates on pre-computed BERT CLS embeddings.
    BERT is never called — the embedding is the input.

    Input:  [batch, turns, bert_dim]
    Output: [batch, num_labels]

    Shared pipeline for all model types:
      embedding [bert_dim] → Linear → Tanh → Dropout → LayerNorm  [proj_dim]
      → sequence model  →  MLP classifier  [num_labels]

    model_type:
      "qlstm"     — QLSTM, angle encoding (RY per qubit), n features per qubit
      "lstm"      — classical nn.LSTM, same hidden_dim
      "vqc"       — angle-encoded VQC, mean-pool turns
      "qlstm-amp" — QLSTM, amplitude encoding, 2^n features per qubit
      "vqc-amp"   — amplitude VQC, StronglyEntanglingLayers (our best)
      "qnn"       — QNN matching paper's EfficientSU2 (RY+RZ+ring CNOT)
                    all three amp variants auto-set proj_dim=2^n_qubits
      "vqc-claqs" — CLAQS-inspired: shared ansatz across n_chunks amplitude
                    chunks, L1 normalisation per chunk; proj_dim=n_chunks*2^n_qubits
      "mlp"       — 2-hidden-layer MLP (strong classical baseline)
      "linear"    — linear probe (weakest baseline)

    Amplitude encoding (qlstm-amp / vqc-amp):
      The projection outputs 2^n_qubits features which are L2-normalised
      and loaded into the quantum state as amplitudes. With 8 qubits this
      encodes 256 values simultaneously — exponentially more than angle
      encoding's 8 values.
    """

    def __init__(
        self,
        bert_dim:   int = 768,
        proj_dim:   int = 32,
        hidden_dim: int = 8,
        n_qubits:   int = 8,
        q_layers:   int = 2,
        q_depth:    int = 3,
        num_labels: int = 2,
        model_type: str = "qlstm",
        n_uploads:  int = 4,
        n_measure:  int = 2,
        n_chunks:   int = 4,
        noise_type: str = "none",
        noise_p:    float = 0.0,
    ) -> None:
        if model_type not in EMB_MODEL_TYPES:
            raise ValueError(f"model_type must be one of {EMB_MODEL_TYPES}")
        super().__init__()
        self.model_type = model_type

        # Amplitude-encoding models require proj_dim == 2^n_qubits;
        # vqc-claqs requires proj_dim == n_chunks * 2^n_qubits.
        amp_dim   = 2 ** n_qubits
        amp_types = ("qlstm-amp", "vqc-amp", "vqc-ancilla", "qnn")
        if model_type in ("vqc-claqs", "vqc-claqs-classical"):
            eff_proj_dim = n_chunks * amp_dim
        elif model_type in amp_types:
            eff_proj_dim = amp_dim
        else:
            eff_proj_dim = proj_dim

        self.proj = nn.Sequential(
            nn.Linear(bert_dim, eff_proj_dim),
            nn.Tanh(),
            nn.Dropout(0.1),
        )
        self.norm = nn.LayerNorm(eff_proj_dim)

        if model_type == "qlstm":
            self.seq_model = QLSTM(eff_proj_dim, hidden_dim, n_qubits, q_layers)
            clf_in = hidden_dim

        elif model_type == "qlstm-bu":
            # Batch uploading QLSTM: compresses to n_uploads*n_qubits then feeds
            # n_qubits per upload round — sees n_uploads× more features than standard QLSTM.
            self.seq_model = QLSTMBatchUpload(eff_proj_dim, hidden_dim, n_qubits, n_uploads)
            clf_in = hidden_dim

        elif model_type == "lstm":
            # Pre-project when input is much wider than hidden_dim to avoid
            # 1024→10 single-step compression (numerically brutal for LSTM gates).
            if eff_proj_dim > hidden_dim * 4:
                lstm_in = max(hidden_dim * 8, 32)
                self.lstm_pre = nn.Linear(eff_proj_dim, lstm_in)
            else:
                lstm_in = eff_proj_dim
                self.lstm_pre = None
            self.seq_model = nn.LSTM(lstm_in, hidden_dim, batch_first=True)
            clf_in = hidden_dim

        elif model_type == "vqc":
            self.vqc_pre = nn.Linear(eff_proj_dim, n_qubits)
            self.vqc     = VQCBlock(n_qubits, q_depth)
            clf_in       = n_qubits

        elif model_type == "qlstm-amp":
            self.seq_model = QLSTMAmp(eff_proj_dim, n_qubits, n_qubits, q_layers)
            clf_in = n_qubits

        elif model_type == "vqc-amp":
            if noise_p > 0 and noise_type != "none":
                self.vqc = VQCBlockAmpNoisy(n_qubits, q_depth, noise_type, noise_p)
            else:
                self.vqc = VQCBlockAmp(n_qubits, q_depth)
            clf_in   = n_qubits

        elif model_type == "qnn":
            # Paper's architecture: EfficientSU2 ansatz + amplitude encoding
            if noise_p > 0 and noise_type != "none":
                self.vqc = QNNBlockNoisy(n_qubits, q_depth, noise_type, noise_p)
            else:
                self.vqc = QNNBlock(n_qubits, q_depth)
            clf_in   = n_qubits

        elif model_type == "vqc-ancilla":
            # Italian paper: amplitude encoding, measure only n_measure out of n_qubits
            self.vqc = VQCAncilla(n_qubits, q_depth, n_measure)
            clf_in   = n_measure

        elif model_type == "vqc-claqs":
            # CLAQS-inspired: shared-ansatz on n_chunks amplitude chunks of 2^n_qubits each.
            # When noise_p > 0, route through the noise-augmented variant (default.mixed device).
            if noise_p > 0 and noise_type != "none":
                self.vqc = VQCBlockCLAQSNoisy(
                    n_qubits=n_qubits, q_depth=q_depth, n_chunks=n_chunks,
                    noise_type=noise_type, noise_p=noise_p,
                )
            else:
                self.vqc = VQCBlockCLAQS(n_qubits, q_depth, n_chunks)
            clf_in   = n_qubits

        elif model_type == "vqc-claqs-classical":
            # Dead-VQC ablation control: identical CLAQS interface (chunking,
            # per-chunk L1-norm, shared map, 8-dim tanh-bounded output) with the
            # quantum circuit replaced by a classical linear map. Isolates the
            # quantum contribution while holding proj + head + bottleneck fixed.
            self.vqc = CLAQSClassicalBlock(n_qubits, q_depth, n_chunks)
            clf_in   = n_qubits

        elif model_type == "mlp":
            # Strong classical baseline: compresses to hidden_dim to match quantum output width
            self.seq_model = nn.Sequential(
                nn.Linear(eff_proj_dim, eff_proj_dim // 4),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(eff_proj_dim // 4, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
            )
            clf_in = hidden_dim

        else:  # "linear" — linear probe compressed to hidden_dim
            self.seq_model = nn.Linear(eff_proj_dim, hidden_dim)
            clf_in = hidden_dim

        self.classifier = nn.Sequential(
            nn.LayerNorm(clf_in),
            nn.Linear(clf_in, clf_in * 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(clf_in * 4, num_labels),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        # embedding: [batch, turns, bert_dim]
        x = self.norm(self.proj(embedding))        # [batch, turns, eff_proj_dim]

        if self.model_type in ("qlstm", "qlstm-bu"):
            h = self.seq_model(x)                  # [batch, hidden_dim]

        elif self.model_type == "lstm":
            if self.lstm_pre is not None:
                x = self.lstm_pre(x)
            _, (h, _) = self.seq_model(x)
            h = h.squeeze(0)                       # [batch, hidden_dim]

        elif self.model_type == "vqc":
            pooled  = x.mean(dim=1)
            encoded = torch.tanh(self.vqc_pre(pooled))
            h       = self.vqc(encoded)            # [batch, n_qubits]

        elif self.model_type == "qlstm-amp":
            h = self.seq_model(x)                  # [batch, n_qubits]

        elif self.model_type in ("vqc-amp", "qnn", "vqc-ancilla", "vqc-claqs",
                                  "vqc-claqs-classical"):
            h = self.vqc(x.mean(dim=1))            # [batch, n_qubits or n_measure]

        elif self.model_type == "mlp":
            h = self.seq_model(x.mean(dim=1))      # [batch, eff_proj_dim]

        else:  # "linear"
            h = self.seq_model(x.mean(dim=1))      # [batch, hidden_dim]

        return self.classifier(h)                  # [batch, num_labels]
