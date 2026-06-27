from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel

from .qlstm import QLSTM

# Valid model_type values and what they replace the QLSTM with.
MODEL_TYPES = ("qlstm", "frozen-qlstm", "lstm", "pool")


class BertQLSTMClassifier(nn.Module):
    """
    Pipeline:
      text → DistilBERT [CLS] per turn → projection → LayerNorm
           → sequence model → MLP classifier

    The sequence model is swapped via model_type for ablation studies:

      "qlstm"        – full QLSTM (quantum gates, all params trained)
      "frozen-qlstm" – QLSTM with quantum circuit weights frozen at random init;
                       only the pre/post linear layers inside each gate train.
                       Tests whether the *learned* quantum state matters vs random.
      "lstm"         – classical nn.LSTM with the same hidden_dim.
                       Direct apples-to-apples classical vs quantum comparison.
      "pool"         – no sequence model; mean-pool turn embeddings and classify.
                       Lower bound: shows what BERT alone can do without any
                       sequence reasoning layer.
    """

    def __init__(
        self,
        encoder_name: str = "distilbert-base-uncased",
        bert_dim: int = 768,
        proj_dim: int = 64,
        hidden_dim: int = 16,
        n_qubits: int = 8,
        q_layers: int = 2,
        num_labels: int = 2,
        freeze_bert: bool = False,
        model_type: str = "qlstm",
    ) -> None:
        if model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}, got {model_type!r}")

        super().__init__()
        self.model_type = model_type

        # ------------------------------------------------------------------
        # BERT encoder
        # ------------------------------------------------------------------
        self.encoder = AutoModel.from_pretrained(encoder_name)
        if freeze_bert:
            for p in self.encoder.parameters():
                p.requires_grad = False

        # ------------------------------------------------------------------
        # Projection: BERT dim → compact feature space
        # ------------------------------------------------------------------
        self.proj = nn.Sequential(
            nn.Linear(bert_dim, proj_dim),
            nn.Tanh(),
            nn.Dropout(0.1),
        )
        self.norm = nn.LayerNorm(proj_dim)

        # ------------------------------------------------------------------
        # Sequence model (swappable)
        # ------------------------------------------------------------------
        if model_type in ("qlstm", "frozen-qlstm"):
            self.seq_model = QLSTM(
                input_dim=proj_dim,
                hidden_dim=hidden_dim,
                n_qubits=n_qubits,
                q_layers=q_layers,
            )
            if model_type == "frozen-qlstm":
                # Freeze only the quantum circuit weight tensors inside TorchLayer.
                # The pre/post linear layers remain trainable so gradients can
                # still flow; only the parameterised angles are locked.
                for name, param in self.seq_model.named_parameters():
                    if "qlayer" in name:
                        param.requires_grad = False
            classifier_in = hidden_dim

        elif model_type == "lstm":
            # Standard PyTorch LSTM — same hidden_dim as QLSTM for fair comparison.
            self.seq_model = nn.LSTM(
                input_size=proj_dim,
                hidden_size=hidden_dim,
                batch_first=True,
            )
            classifier_in = hidden_dim

        else:  # "pool"
            self.seq_model = None          # mean-pool in forward()
            classifier_in  = proj_dim      # pool output dim = proj_dim

        # ------------------------------------------------------------------
        # Classifier head
        # ------------------------------------------------------------------
        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_in),
            nn.Linear(classifier_in, classifier_in * 4),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(classifier_in * 4, num_labels),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _encode_turns(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        input_ids:      [batch, turns, tokens]
        attention_mask: [batch, turns, tokens]
        returns:        [batch, turns, bert_dim]
        """
        bsz, turns, tokens = input_ids.shape
        flat_ids  = input_ids.view(bsz * turns, tokens)
        flat_mask = attention_mask.view(bsz * turns, tokens)
        out = self.encoder(input_ids=flat_ids, attention_mask=flat_mask)
        cls = out.last_hidden_state[:, 0, :]   # [CLS] token
        return cls.view(bsz, turns, -1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        turn_embs = self._encode_turns(input_ids, attention_mask)  # [B, T, 768]
        projected = self.proj(turn_embs)                            # [B, T, proj_dim]
        projected = self.norm(projected)                            # [B, T, proj_dim]

        if self.model_type in ("qlstm", "frozen-qlstm"):
            h = self.seq_model(projected)                          # [B, hidden_dim]

        elif self.model_type == "lstm":
            _, (h, _) = self.seq_model(projected)                  # h: [1, B, hidden_dim]
            h = h.squeeze(0)                                        # [B, hidden_dim]

        else:  # "pool"
            h = projected.mean(dim=1)                              # [B, proj_dim]

        return self.classifier(h)                                   # [B, num_labels]
