from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import os
import subprocess
import time
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .embed     import EmbeddingDataset, build_embedding_cache
from .metrics   import compute_metrics
from .model_emb import EmbeddingClassifier
from .perturb   import gaussian_embedding_noise


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "experiment", "model", "seed", "n_qubits",
    "noise_type", "noise_param", "eval_noise_p", "repeat",
    "val_auprc", "val_f1", "val_ece", "val_brier", "threshold",
    "time_seconds", "git_sha", "timestamp",
]


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def _open_csv_append(path: str | Path) -> tuple[csv.DictWriter, "object"]:
    """Open the CSV for append, writing the header iff the file is new."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    f = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    if new_file:
        writer.writeheader()
    return writer, f


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def _load_checkpoint(path: str | Path, device: torch.device) -> tuple[EmbeddingClassifier, dict]:
    """Reconstruct EmbeddingClassifier from a checkpoint and return (model, ckpt_dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg  = ckpt["args"]
    model = EmbeddingClassifier(
        bert_dim   = cfg.get("bert_dim", 768),
        proj_dim   = cfg.get("proj_dim", 32),
        hidden_dim = cfg.get("hidden_dim", 8),
        n_qubits   = cfg.get("n_qubits", 8),
        q_layers   = cfg.get("q_layers", 2),
        q_depth    = cfg.get("q_depth", 3),
        model_type = ckpt["model_type"],
        n_uploads  = cfg.get("n_uploads", 4),
        n_measure  = cfg.get("n_measure", 2),
        n_chunks   = cfg.get("n_chunks", 4),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _expand_checkpoint_globs(patterns: Iterable[str]) -> list[Path]:
    """Expand each pattern via glob; deduplicate; sort for determinism."""
    seen: set[Path] = set()
    out:  list[Path] = []
    for pat in patterns:
        for match in sorted(glob.glob(pat)):
            p = Path(match).resolve()
            if p not in seen:
                seen.add(p)
                out.append(p)
    return out


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def _inference(
    model:    EmbeddingClassifier,
    embeds:   torch.Tensor,           # [N, turns, bert_dim] -- already on device
    labels:   list[int],
    device:   torch.device,
    batch:    int = 32,
):
    """Run inference, return Metrics dataclass."""
    probs: list[float] = []
    n = embeds.shape[0]
    for start in range(0, n, batch):
        chunk = embeds[start : start + batch]
        logits = model(chunk)
        p = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
        probs.extend(p)
    return compute_metrics(labels, probs)


# ---------------------------------------------------------------------------
# Sweep: embedding-Gaussian (Experiment 3)
# ---------------------------------------------------------------------------

def sweep_embedding_gaussian(
    checkpoints:  list[Path],
    sigma_levels: list[float],
    repeats:      int,
    output_csv:   str | Path,
    val_cache:    Path,
    device:       torch.device,
    seed_base:    int = 1234,
) -> None:
    val_ds   = EmbeddingDataset(val_cache)
    labels   = val_ds.get_labels()
    embeds_cpu = val_ds.embeddings           # [N, turns, bert_dim]

    writer, fp = _open_csv_append(output_csv)
    sha = _git_sha()

    try:
        for ckpt_path in tqdm(checkpoints, desc="checkpoints"):
            model, ckpt = _load_checkpoint(ckpt_path, device)
            cfg = ckpt["args"]
            model_type = ckpt["model_type"]
            train_seed = int(ckpt.get("seed", -1))
            n_qubits   = int(cfg.get("n_qubits", 0))

            for sigma in sigma_levels:
                # For sigma=0, only run a single repeat (deterministic).
                rep_count = 1 if sigma == 0 else repeats
                for r in range(rep_count):
                    # Reproducible per-(ckpt, sigma, repeat) noise.
                    gen = torch.Generator(device="cpu").manual_seed(
                        seed_base + 1000 * int(sigma * 1e4) + r
                    )
                    noisy = gaussian_embedding_noise(embeds_cpu, sigma, gen).to(device)

                    t0 = time.time()
                    m  = _inference(model, noisy, labels, device)
                    elapsed = time.time() - t0

                    writer.writerow({
                        "experiment":   "exp3_embedding_gaussian",
                        "model":        model_type,
                        "seed":         train_seed,
                        "n_qubits":     n_qubits,
                        "noise_type":   "gaussian_embedding",
                        "noise_param":  sigma,
                        "eval_noise_p": "",
                        "repeat":       r,
                        "val_auprc":    round(m.auprc, 6),
                        "val_f1":       round(m.f1, 6),
                        "val_ece":      round(m.ece, 6),
                        "val_brier":    round(m.brier, 6),
                        "threshold":    round(m.threshold, 6),
                        "time_seconds": round(elapsed, 3),
                        "git_sha":      sha,
                        "timestamp":    dt.datetime.now().isoformat(timespec="seconds"),
                    })
                    fp.flush()  # so progress is visible / crash-resistant
            # free model before next checkpoint -- helps with quantum sims
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None
    finally:
        fp.close()


# ---------------------------------------------------------------------------
# Stubs for later sweep types -- raise NotImplementedError so CLI is forward-stable
# ---------------------------------------------------------------------------

def sweep_inference_gate_noise(
    checkpoints:  list[Path],
    noise_levels: list[float],
    output_csv:   str | Path,
    val_cache:    Path,
    device:       torch.device,
) -> None:
    """
    Experiment 2: inference-time gate noise sweep.

    For each (vqc-claqs) checkpoint, swap the noiseless VQC block for a noisy
    one (default.mixed device) with the trained weights loaded, then evaluate
    at every eval_noise_p in noise_levels.

    Only vqc-claqs is supported in this sweep (the only model with a noisy block).
    Other model types are skipped with a warning.
    """
    from .vqc_noisy import VQCBlockCLAQSNoisy

    val_ds   = EmbeddingDataset(val_cache)
    labels   = val_ds.get_labels()
    embeds   = val_ds.embeddings.to(device)

    writer, fp = _open_csv_append(output_csv)
    sha = _git_sha()

    try:
        for ckpt_path in tqdm(checkpoints, desc="checkpoints"):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg  = ckpt["args"]
            model_type = ckpt["model_type"]
            train_seed = int(ckpt.get("seed", -1))
            train_noise_p = float(cfg.get("noise_p", 0.0))
            n_qubits   = int(cfg.get("n_qubits", 0))
            n_chunks   = int(cfg.get("n_chunks", 4))
            q_depth    = int(cfg.get("q_depth", 3))

            if model_type != "vqc-claqs":
                print(f"[exp2] SKIP {ckpt_path.name}: model_type={model_type} (only vqc-claqs supported)")
                continue

            # Build a full EmbeddingClassifier with a noisy VQC block so we can run inference
            # using the same projection + classifier. Re-use the trained weights.
            model, _ = _load_checkpoint(ckpt_path, device)
            # Replace the (noiseless) vqc block with a noisy version + copy weights
            noisy_block = VQCBlockCLAQSNoisy(
                n_qubits=n_qubits, q_depth=q_depth, n_chunks=n_chunks,
                noise_type="depolarizing", noise_p=0.0,
            ).to(device)
            # If checkpoint was trained noisy, weights are already shape-compatible.
            with torch.no_grad():
                noisy_block.qlayer.weights.data.copy_(model.vqc.qlayer.weights.data)
            model.vqc = noisy_block
            model.eval()

            for eval_p in noise_levels:
                noisy_block.set_noise_p(eval_p)
                t0 = time.time()
                m  = _inference(model, embeds, labels, device)
                elapsed = time.time() - t0

                writer.writerow({
                    "experiment":   "exp2_inference_gate_noise",
                    "model":        model_type,
                    "seed":         train_seed,
                    "n_qubits":     n_qubits,
                    "noise_type":   "depolarizing",
                    "noise_param":  train_noise_p,   # the noise the CKPT was trained at
                    "eval_noise_p": eval_p,          # the noise we evaluate at
                    "repeat":       0,
                    "val_auprc":    round(m.auprc, 6),
                    "val_f1":       round(m.f1, 6),
                    "val_ece":      round(m.ece, 6),
                    "val_brier":    round(m.brier, 6),
                    "threshold":    round(m.threshold, 6),
                    "time_seconds": round(elapsed, 3),
                    "git_sha":      sha,
                    "timestamp":    dt.datetime.now().isoformat(timespec="seconds"),
                })
                fp.flush()
            del model, noisy_block
            torch.cuda.empty_cache() if device.type == "cuda" else None
    finally:
        fp.close()


def sweep_text_perturbation(*args, **kwargs):
    raise NotImplementedError(
        "text-perturbation sweep not yet implemented (Experiment 4). "
        "Will land in a follow-up commit on the noise-path branch."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generic noise-sweep evaluator on saved EmbeddingClassifier checkpoints."
    )
    p.add_argument(
        "--sweep-type",
        required=True,
        choices=["embedding-gaussian", "inference-gate-noise", "text-perturbation"],
    )
    p.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more checkpoint paths (glob patterns supported, e.g. runs/emb_*_s*.pt)",
    )
    p.add_argument(
        "--output",
        required=True,
        help="CSV file to append rows to (will be created if missing)",
    )
    p.add_argument(
        "--sigma-levels",
        nargs="+",
        type=float,
        default=[0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
        help="Gaussian-noise sigma values (only used for embedding-gaussian sweep)",
    )
    p.add_argument(
        "--noise-levels",
        nargs="+",
        type=float,
        default=[0.0, 1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1],
        help="Gate-noise probabilities (only used for inference-gate-noise sweep)",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=10,
        help="Number of noise re-samples per (checkpoint, sigma); sigma=0 always runs once.",
    )
    p.add_argument(
        "--encoder",
        default="distilbert-base-uncased",
    )
    p.add_argument(
        "--dataset-config",
        default="toxicchat0124",
    )
    p.add_argument("--max-turns",  type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument(
        "--limit",
        type=int,
        default=1024,
        help="Training-set size cap used to look up the matching val cache.",
    )
    p.add_argument("--embed-cache-dir", default="runs/emb_cache")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
    )
    p.add_argument(
        "--seed-base",
        type=int,
        default=1234,
        help="Base seed for reproducible noise generation across repeats.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Device selection
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[eval_noisy] device = {device}")
    print(f"[eval_noisy] sweep = {args.sweep_type}  output = {args.output}")

    # Expand checkpoint globs.
    ckpts = _expand_checkpoint_globs(args.checkpoints)
    if not ckpts:
        raise SystemExit(f"No checkpoints matched: {args.checkpoints}")
    print(f"[eval_noisy] {len(ckpts)} checkpoint(s) matched")
    for c in ckpts:
        print(f"    {c}")

    # Locate (or build) the val embedding cache that matches the checkpoints'
    # training settings. We just need the validation slice, but build_embedding_cache
    # creates both train + val so we point it at the same settings.
    _, val_cache = build_embedding_cache(
        encoder_name   = args.encoder,
        dataset_config = args.dataset_config,
        max_turns      = args.max_turns,
        max_tokens     = args.max_tokens,
        out_dir        = args.embed_cache_dir,
        limit          = args.limit,
        device_str     = str(device),
    )
    print(f"[eval_noisy] val cache = {val_cache}")

    if args.sweep_type == "embedding-gaussian":
        sweep_embedding_gaussian(
            checkpoints  = ckpts,
            sigma_levels = list(args.sigma_levels),
            repeats      = args.repeats,
            output_csv   = args.output,
            val_cache    = val_cache,
            device       = device,
            seed_base    = args.seed_base,
        )
    elif args.sweep_type == "inference-gate-noise":
        sweep_inference_gate_noise(
            checkpoints  = ckpts,
            noise_levels = list(args.noise_levels),
            output_csv   = args.output,
            val_cache    = val_cache,
            device       = device,
        )
    elif args.sweep_type == "text-perturbation":
        sweep_text_perturbation(
            checkpoints  = ckpts,
            output_csv   = args.output,
            val_cache    = val_cache,
            device       = device,
        )

    print(f"\n[eval_noisy] done. Rows appended to {args.output}")


if __name__ == "__main__":
    main()
