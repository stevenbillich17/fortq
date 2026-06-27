from __future__ import annotations

import csv
import datetime as dt
import subprocess
from pathlib import Path

import torch

from .embed     import EmbeddingDataset, build_embedding_cache
from .metrics   import compute_metrics
from .model_emb import EmbeddingClassifier


CKPT_DIR  = Path("runs")
OUT_CSV   = Path("noisy_results/csv/baseline_comparison.csv")

# All model families to compare. Each gets {s0, s1, s2}.
MODELS = [
    "linear", "mlp", "lstm",
    "qlstm", "qlstm-bu",
    "vqc", "vqc-amp", "vqc-ancilla", "qnn",
    "vqc-claqs",
]


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def _build_model(ckpt: dict, device: torch.device) -> EmbeddingClassifier:
    cfg = ckpt["args"]
    model = EmbeddingClassifier(
        bert_dim   = 768,
        proj_dim   = cfg.get("proj_dim", 32),
        hidden_dim = cfg.get("hidden_dim", 8),
        n_qubits   = cfg.get("n_qubits", 8),
        q_layers   = cfg.get("q_layers", 2),
        q_depth    = cfg.get("q_depth", 3),
        model_type = ckpt["model_type"],
        n_uploads  = cfg.get("n_uploads", 4),
        n_measure  = cfg.get("n_measure", 2),
        n_chunks   = cfg.get("n_chunks", 4),
        noise_type = cfg.get("noise_type", "none"),
        noise_p    = cfg.get("noise_p", 0.0),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _val_metrics(model, embeds: torch.Tensor, labels: list[int], batch: int = 32):
    probs: list[float] = []
    for start in range(0, embeds.shape[0], batch):
        chunk  = embeds[start:start + batch]
        logits = model(chunk)
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return compute_metrics(labels, probs)


def main() -> None:
    device = torch.device("cpu")
    sha    = _git_sha()
    print(f"[compare] device = {device}  sha = {sha}")

    _, val_cache = build_embedding_cache(
        encoder_name="distilbert-base-uncased", dataset_config="toxicchat0124",
        max_turns=1, max_tokens=128, out_dir="runs/emb_cache",
        limit=1024, device_str="cpu",
    )
    val_ds = EmbeddingDataset(val_cache)
    labels = val_ds.get_labels()
    embeds = val_ds.embeddings.to(device)
    print(f"[compare] val = {len(labels)} examples")

    rows: list[dict] = []
    for mt in MODELS:
        for seed in (0, 1, 2):
            ck = CKPT_DIR / f"emb_{mt}_s{seed}.pt"
            if not ck.exists():
                print(f"[compare] SKIP {ck.name} (missing)")
                continue
            ckpt = torch.load(ck, map_location=device, weights_only=False)
            cfg  = ckpt["args"]
            try:
                model = _build_model(ckpt, device)
            except Exception as e:
                print(f"[compare] FAIL {ck.name}: {e}")
                continue
            m = _val_metrics(model, embeds, labels)
            saved_auprc = float(ckpt.get("best_auprc", 0.0))
            drift = abs(m.auprc - saved_auprc)
            print(f"[compare] {mt:>14}  s{seed}  fresh_auprc={m.auprc:.4f}  saved_auprc={saved_auprc:.4f}  drift={drift:.4f}  ece={m.ece:.4f}  brier={m.brier:.4f}")
            rows.append({
                "model":       mt,
                "seed":        seed,
                "n_qubits":    int(cfg.get("n_qubits", 0)),
                "n_params":    sum(p.numel() for p in model.parameters() if p.requires_grad),
                "val_auprc":   round(saved_auprc, 6),
                "val_auprc_recomputed": round(m.auprc, 6),
                "val_precision": round(float(ckpt.get("val_precision", m.precision)), 6),
                "val_recall":    round(float(ckpt.get("val_recall",    m.recall)),    6),
                "val_f1":        round(float(ckpt.get("val_f1",        m.f1)),        6),
                "val_ece":     round(float(m.ece),     6),
                "val_brier":   round(float(m.brier),   6),
                "threshold":   round(float(ckpt.get("val_threshold", m.threshold)), 6),
                "git_sha":     sha,
                "timestamp":   dt.datetime.now().isoformat(timespec="seconds"),
            })
            del model

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys()) if rows else []
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n[compare] wrote {len(rows)} row(s) to {OUT_CSV}")


if __name__ == "__main__":
    main()
