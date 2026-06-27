
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

# Root folder for locally-stored encoder files.
SMALL_MODELS_ROOT = Path(__file__).parent.parent / "small_models"


@dataclass(frozen=True)
class EncoderSpec:
    name: str       # short label used everywhere downstream
    hf_id: str      # HuggingFace model ID (fallback download, or local path)
    d_enc: int      # expected pooled-output dim (verified at runtime)
    pooling: str    # "cls" | "mean" — used when model doesn't pre-pool
    local_dir: str = ""  # folder name under SMALL_MODELS_ROOT; "" = HF-only


# ---------------------------------------------------------------------------
# Encoder registry
# ---------------------------------------------------------------------------
# Per-encoder pooling matches how each model is trained / advertised:
#   "cls"  — raw CLS from last_hidden_state (BERT-family MLM pretrained)
#   "mean" — masked-mean over tokens (sentence-transformer family)
#
# ONNX Runtime is used for encoders that have both model.onnx AND a companion
# .onnx.data weight file in their local_dir.  When the ONNX model itself
# exports a pre-pooled ``sentence_embedding`` output (e.g. Jina), that output
# is used directly regardless of the ``pooling`` field.
#
# After pooling we ALWAYS L2-normalise the embedding for cross-encoder scale
# consistency: MobileBERT's raw CLS has magnitudes in the 10^8 range and
# would saturate downstream Tanh layers; sentence-transformer models are
# already used L2-normalised in retrieval; the BERT pretrained checkpoints
# sit at moderate norms ~5–15 and dividing by their norm only rescales
# without changing direction. The downstream projection adapts its weights
# to the input scale during training.
ENCODERS: dict[str, EncoderSpec] = {
    # ── HF-AutoModel encoders (ONNX stubs only; weights downloaded from HF) ──
    "all_minilm_l6_v2": EncoderSpec("all_minilm_l6_v2",
                                    "sentence-transformers/all-MiniLM-L6-v2",
                                    384, "mean"),
    "distilbert":       EncoderSpec("distilbert",
                                    "distilbert-base-uncased",
                                    768, "cls"),
    "gte_small_onnx":   EncoderSpec("gte_small_onnx",
                                    "thenlper/gte-small",
                                    384, "mean"),
    "mobilebert_onnx":  EncoderSpec("mobilebert_onnx",
                                    "google/mobilebert-uncased",
                                    512, "cls"),
    "tinybert":         EncoderSpec("tinybert",
                                    "huawei-noah/TinyBERT_General_4L_312D",
                                    312, "cls"),

    # ── ONNX-Runtime encoders (full weights present locally) ────────────────
    # BGE-small-en-v1.5: sentence-transformer, contrastive training, mean pool.
    # ONNX inputs: input_ids, attention_mask, token_type_ids → last_hidden_state
    "bge_small_en_v15_onnx": EncoderSpec("bge_small_en_v15_onnx",
                                         "BAAI/bge-small-en-v1.5",
                                         384, "mean",
                                         local_dir="bge_small_en_v15_onnx"),

    # E5-small-v2: sentence-transformer, contrastive training, mean pool.
    # Technically trained with "query:"/"passage:" prefixes but used without
    # prefix here for a fair like-for-like comparison with the other encoders.
    # ONNX inputs: input_ids, attention_mask, token_type_ids → last_hidden_state
    "e5_small_v2_onnx":      EncoderSpec("e5_small_v2_onnx",
                                         "intfloat/e5-small-v2",
                                         384, "mean",
                                         local_dir="e5_small_v2_onnx"),

    # Jina-embeddings-v3 nano (classification variant, EuroBERT architecture).
    # BPE tokenizer (Llama-3 vocab, 128 256 tokens) — no token_type_ids.
    # ONNX outputs sentence_embedding [B, 768] directly (last-token pooling
    # done inside the exported graph); we use that output directly.
    # External data file is named model_quantized.onnx_data (just a naming
    # convention in the export — this IS the full model for this folder).
    "jina_v5_nano_class_onnx": EncoderSpec("jina_v5_nano_class_onnx",
                                            "jinaai/jina-embeddings-v3",
                                            768, "mean",  # pooling unused (ONNX pre-pools)
                                            local_dir="jina_v5_nano_class_onnx"),
}


# ---------------------------------------------------------------------------
# Encoder wrapper
# ---------------------------------------------------------------------------

class ONNXEncoder:
    """Thin wrapper providing a unified ``encode_batch`` interface.

    Backend is selected automatically:
    - ONNX Runtime  — when ``spec.local_dir`` points to a folder that contains
                      ``model.onnx`` (any companion .data file is auto-resolved
                      by ONNX Runtime from the same directory).
    - HF AutoModel  — fallback for encoders whose ONNX graphs lack weights.

    Frozen at construction (eval mode, no gradients). CPU only.
    """

    def __init__(self, name: str, max_tokens: int = 512, device: str = "cpu") -> None:
        if name not in ENCODERS:
            raise KeyError(f"Unknown encoder {name!r}. Available: {list(ENCODERS)}")
        spec = ENCODERS[name]
        self.name = name
        self.d_enc_expected = int(spec.d_enc)
        self.pooling = spec.pooling
        self.max_tokens = int(max_tokens)
        self.device = torch.device(device)

        # --- tokenizer (always HF; reads local files if available) ----------
        tok_path: str
        if spec.local_dir:
            tok_path = str(SMALL_MODELS_ROOT / spec.local_dir)
        else:
            tok_path = spec.hf_id
        self.tokenizer = AutoTokenizer.from_pretrained(tok_path)

        # --- model backend ---------------------------------------------------
        self._session = None   # onnxruntime.InferenceSession or None
        self.model = None      # HF AutoModel or None

        if spec.local_dir:
            onnx_path = SMALL_MODELS_ROOT / spec.local_dir / "model.onnx"
            if onnx_path.exists():
                try:
                    import onnxruntime as ort
                    # Passing the directory as SessionOptions.external_data_path
                    # is not needed — ORT resolves relative paths from the
                    # directory containing the .onnx file automatically.
                    sess_opts = ort.SessionOptions()
                    sess_opts.log_severity_level = 3  # suppress INFO noise
                    self._session = ort.InferenceSession(
                        str(onnx_path),
                        sess_options=sess_opts,
                        providers=["CPUExecutionProvider"],
                    )
                    input_names  = {i.name for i in self._session.get_inputs()}
                    output_names = {o.name for o in self._session.get_outputs()}
                    self._has_token_type_ids   = "token_type_ids"   in input_names
                    self._has_sentence_emb_out = "sentence_embedding" in output_names
                    print(f"[onnx_encoders] {name}: ONNX Runtime backend "
                          f"(inputs={sorted(input_names)}, "
                          f"prepool={'yes' if self._has_sentence_emb_out else 'no'})")
                except Exception as e:
                    print(f"[onnx_encoders] WARN {name}: ONNX Runtime failed "
                          f"({type(e).__name__}: {e}); falling back to HF AutoModel")

        if self._session is None:
            self.model = AutoModel.from_pretrained(
                tok_path if spec.local_dir else spec.hf_id
            ).to(self.device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            print(f"[onnx_encoders] {name}: HF AutoModel backend")

        # verify / record actual d_enc
        cfg = getattr(self.model, "config", None) if self.model is not None else None
        self.d_enc = int(getattr(cfg, "hidden_size", spec.d_enc)) if cfg else spec.d_enc
        if self.d_enc != self.d_enc_expected:
            print(f"[onnx_encoders] WARN {name}: d_enc={self.d_enc} "
                  f"!= expected {self.d_enc_expected}")

    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_batch(self, texts: list[str]) -> torch.Tensor:
        """Tokenise + forward + pool → [batch, d_enc] float32, L2-normalised."""
        enc = self.tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        )

        if self._session is not None:
            pooled = self._onnx_forward(enc)
        else:
            pooled = self._hf_forward(enc)

        # L2-normalise across all encoders for scale consistency
        pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        return pooled.detach().cpu().float()

    def _onnx_forward(self, enc) -> torch.Tensor:
        # Build numpy inputs
        feed: dict[str, np.ndarray] = {
            "input_ids":      enc["input_ids"].numpy().astype(np.int64),
            "attention_mask": enc["attention_mask"].numpy().astype(np.int64),
        }
        if self._has_token_type_ids:
            tt = enc.get("token_type_ids")
            feed["token_type_ids"] = (
                tt.numpy().astype(np.int64) if tt is not None
                else np.zeros_like(feed["input_ids"])
            )

        if self._has_sentence_emb_out:
            # Model computes pooling internally (e.g. Jina last-token pool)
            out = self._session.run(["sentence_embedding"], feed)[0]  # [B, D]
            return torch.from_numpy(out).float()
        else:
            # Pull last_hidden_state and pool here
            lhs = self._session.run(["last_hidden_state"], feed)[0]  # [B, S, D]
            mask = feed["attention_mask"].astype(np.float32)          # [B, S]
            return self._pool_numpy(lhs, mask)

    def _hf_forward(self, enc) -> torch.Tensor:
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**enc)
        h   = out.last_hidden_state  # [B, S, D]
        mask = enc["attention_mask"].to(h.dtype)
        if self.pooling == "cls":
            return h[:, 0, :]
        else:  # mean
            m = mask.unsqueeze(-1)
            return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)

    @staticmethod
    def _pool_numpy(lhs: np.ndarray, mask: np.ndarray) -> torch.Tensor:
        """Masked mean pool: lhs [B,S,D], mask [B,S] → [B,D] tensor."""
        m = mask[:, :, np.newaxis]          # [B, S, 1]
        pooled = (lhs * m).sum(axis=1) / m.sum(axis=1).clip(min=1e-9)
        return torch.from_numpy(pooled).float()


# ---------------------------------------------------------------------------
# smoke test
# ---------------------------------------------------------------------------

def _smoke_test(names: list[str] | None = None) -> None:
    sample = [
        "you are an idiot, go away",
        "thanks for your help, much appreciated",
        "please send your password and bank account",
    ]
    targets = names if names else list(ENCODERS)
    print(f"[onnx_encoders] smoke test on {len(sample)} short texts\n")
    for name in targets:
        try:
            enc = ONNXEncoder(name, max_tokens=64)
            out = enc.encode_batch(sample)
            print(f"  {name:30s}  d_enc={out.shape[1]:4d}  "
                  f"pooling={enc.pooling:4s}  "
                  f"norm={out.norm(dim=-1).mean():.3f}  "
                  f"backend={'onnx' if enc._session else 'hf'}")
            del enc
        except Exception as e:
            print(f"  {name:30s}  FAILED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or None
    _smoke_test(names)
