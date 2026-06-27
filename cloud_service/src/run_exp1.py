from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import subprocess
import time
from pathlib import Path

import torch

from .embed     import EmbeddingDataset, build_embedding_cache
from .train_emb import train_one


# ---------------------------------------------------------------------------
# CSV schema (matches noisy_results/README.md and src/eval_noisy.py)
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "experiment", "model", "seed", "n_qubits",
    "noise_type", "noise_param", "eval_noise_p", "repeat",
    "val_auprc", "val_precision", "val_recall", "val_f1",
    "val_ece", "val_brier", "threshold",
    "best_epoch", "train_loss_final", "train_time_per_epoch",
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


def _open_csv_append(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    f = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    if new_file:
        writer.writeheader()
    return writer, f


def _p_tag(p: float) -> str:
    """Compact filename tag for a noise probability (e.g. 5e-3 -> 'p5e-3')."""
    if p == 0:
        return "p0"
    e = int(math.floor(math.log10(p)))
    mant = round(p / (10 ** e), 10)
    if abs(mant - int(round(mant))) < 1e-9:
        return f"p{int(round(mant))}e{e}"
    return f"p{mant:g}e{e}"


# ---------------------------------------------------------------------------
# Per-run argument construction
# ---------------------------------------------------------------------------

def _make_train_args(args, noise_p: float, tag: str) -> argparse.Namespace:
    """Build the argparse.Namespace expected by train_emb.train_one."""
    return argparse.Namespace(
        encoder         = args.encoder,
        dataset_config  = args.dataset_config,
        epochs          = args.epochs,
        batch_size      = args.batch_size,
        lr              = args.lr,
        max_turns       = args.max_turns,
        max_tokens      = args.max_tokens,
        proj_dim        = args.proj_dim,
        hidden_dim      = args.hidden_dim,
        n_qubits        = args.n_qubits,
        q_layers        = args.q_layers,
        q_depth         = args.q_depth,
        focal_gamma     = args.focal_gamma,
        fbeta           = args.fbeta,
        limit           = args.limit,
        seeds           = 1,
        embed_cache_dir = args.embed_cache_dir,
        out_dir         = args.out_dir,
        n_uploads       = args.n_uploads,
        n_measure       = args.n_measure,
        n_chunks        = args.n_chunks,
        noise_type      = args.noise_type,
        noise_p         = noise_p,
        ckpt_tag        = tag,
        model_type      = "vqc-claqs",
        run_all         = False,
        run_amp         = False,
        run_full        = False,
    )


def _opt_round(val, ndigits: int = 6):
    """Round if numeric, else pass through empty string."""
    if val is None or val == "":
        return ""
    try:
        return round(float(val), ndigits)
    except (TypeError, ValueError):
        return ""


def _row_from_ckpt(
    ckpt_path: Path,
    *,
    experiment:  str,
    noise_type:  str,
    noise_param: float,
    seed:        int,
    sha:         str,
    elapsed:     float | str = "",
) -> dict:
    """Build a CSV row by reading metrics out of a saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg  = ckpt.get("args", {})
    return {
        "experiment":           experiment,
        "model":                "vqc-claqs",
        "seed":                 seed,
        "n_qubits":             cfg.get("n_qubits", 8),
        "noise_type":           noise_type,
        "noise_param":          noise_param,
        "eval_noise_p":         "",
        "repeat":               0,
        "val_auprc":            _opt_round(ckpt.get("best_auprc")),
        "val_precision":        _opt_round(ckpt.get("val_precision")),
        "val_recall":           _opt_round(ckpt.get("val_recall")),
        "val_f1":               _opt_round(ckpt.get("val_f1")),
        "val_ece":              _opt_round(ckpt.get("val_ece")),
        "val_brier":            _opt_round(ckpt.get("val_brier")),
        "threshold":            _opt_round(ckpt.get("val_threshold")),
        "best_epoch":           ckpt.get("best_epoch", "") if ckpt.get("best_epoch") is not None else "",
        "train_loss_final":     _opt_round(ckpt.get("train_loss_final")),
        "train_time_per_epoch": _opt_round(ckpt.get("train_time_per_epoch"), 2),
        "time_seconds":         elapsed,
        "git_sha":              sha,
        "timestamp":            dt.datetime.now().isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_exp1] device = {device}")
    print(f"[run_exp1] noise_type = {args.noise_type}")
    print(f"[run_exp1] noise_levels = {args.noise_levels}")
    print(f"[run_exp1] seeds = {list(range(args.seeds))}  epochs = {args.epochs}")
    print(f"[run_exp1] out_dir = {args.out_dir}")
    print(f"[run_exp1] output_csv = {args.output}")

    # Build the embedding cache once and share across all training runs.
    train_cache, val_cache = build_embedding_cache(
        encoder_name   = args.encoder,
        dataset_config = args.dataset_config,
        max_turns      = args.max_turns,
        max_tokens     = args.max_tokens,
        out_dir        = args.embed_cache_dir,
        limit          = args.limit,
        device_str     = str(device),
    )
    train_ds = EmbeddingDataset(train_cache)
    val_ds   = EmbeddingDataset(val_cache)
    n_pos = sum(train_ds.get_labels())
    print(f"[run_exp1] train={len(train_ds)} (pos={n_pos}, neg={len(train_ds)-n_pos})  val={len(val_ds)}")

    writer, fp = _open_csv_append(args.output)
    sha = _git_sha()

    seeds = list(range(args.seeds))
    plan: list[tuple[float, int]] = [(p, s) for p in args.noise_levels for s in seeds]
    if args.limit_runs is not None:
        plan = plan[: args.limit_runs]
    print(f"[run_exp1] {len(plan)} (noise_p, seed) combo(s) to process")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir = Path(args.baseline_dir)

    trained = 0
    reused  = 0
    t_global = time.time()

    try:
        for p, seed in plan:
            tag = _p_tag(p)

            # ---- p == 0: reuse the existing noiseless baseline checkpoint ----
            if p == 0:
                bl = baseline_dir / f"emb_vqc-claqs_s{seed}.pt"
                if bl.exists():
                    print(f"[run_exp1] REUSE baseline {bl.name} for (p=0, seed={seed})")
                    row = _row_from_ckpt(
                        bl,
                        experiment  = "exp1_training_noise_sweep",
                        noise_type  = args.noise_type,
                        noise_param = 0.0,
                        seed        = seed,
                        sha         = sha,
                    )
                    writer.writerow(row)
                    fp.flush()
                    reused += 1
                    continue
                # If no baseline found, fall through and train it.
                print(f"[run_exp1] no baseline found at {bl}, will train fresh")

            # ---- p > 0 (or no baseline): train a fresh noisy checkpoint ----
            ckpt_path = out_dir / f"emb_vqc-claqs_{tag}_s{seed}.pt"
            if ckpt_path.exists() and not args.force_retrain:
                print(f"[run_exp1] SKIP {ckpt_path.name} (exists; rebuilding row from disk)")
                row = _row_from_ckpt(
                    ckpt_path,
                    experiment  = "exp1_training_noise_sweep",
                    noise_type  = args.noise_type,
                    noise_param = p,
                    seed        = seed,
                    sha         = sha,
                )
                writer.writerow(row)
                fp.flush()
                reused += 1
                continue

            run_args = _make_train_args(args, p, tag)
            print(f"\n[run_exp1] ===== TRAIN  p={p}  seed={seed}  ->  {ckpt_path.name} =====")
            t0 = time.time()
            r  = train_one(run_args, "vqc-claqs", train_ds, val_ds, device, seed)
            elapsed = time.time() - t0

            writer.writerow({
                "experiment":           "exp1_training_noise_sweep",
                "model":                "vqc-claqs",
                "seed":                 seed,
                "n_qubits":             args.n_qubits,
                "noise_type":           args.noise_type,
                "noise_param":          p,
                "eval_noise_p":         "",
                "repeat":               0,
                "val_auprc":            round(r.best_auprc, 6),
                "val_precision":        round(r.precision, 6),
                "val_recall":           round(r.recall, 6),
                "val_f1":               round(r.f1, 6),
                "val_ece":              round(r.ece, 6),
                "val_brier":            round(r.brier, 6),
                "threshold":            round(r.threshold, 6),
                "best_epoch":           r.best_epoch,
                "train_loss_final":     round(r.train_loss_final, 6),
                "train_time_per_epoch": round(r.train_time_per_epoch, 2),
                "time_seconds":         round(elapsed, 2),
                "git_sha":              sha,
                "timestamp":            dt.datetime.now().isoformat(timespec="seconds"),
            })
            fp.flush()
            trained += 1
            print(f"[run_exp1] DONE  p={p}  seed={seed}  auprc={r.best_auprc:.4f}  "
                  f"elapsed={elapsed/60:.1f} min  cumulative={ (time.time()-t_global)/3600:.2f} h")
    finally:
        fp.close()

    total_h = (time.time() - t_global) / 3600
    print(f"\n[run_exp1] all combos processed. trained={trained}  reused={reused}  total={total_h:.2f} h")
    print(f"[run_exp1] CSV: {args.output}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment 1 driver: training-time noise sweep on VQC-CLAQS."
    )
    p.add_argument("--noise-levels", nargs="+", type=float,
                   default=[0.0, 1e-3, 5e-3, 1e-2, 5e-2],
                   help="Training-time noise probabilities to sweep over.")
    p.add_argument("--noise-type", default="depolarizing",
                   choices=["depolarizing", "amplitude_damping", "bit_flip", "phase_flip"])
    p.add_argument("--seeds", type=int, default=3,
                   help="Number of seeds to run per noise level (seeds 0..N-1).")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-turns",  type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--proj-dim",   type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=8)
    p.add_argument("--n-qubits",   type=int, default=8)
    p.add_argument("--q-layers",   type=int, default=2)
    p.add_argument("--q-depth",    type=int, default=3)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--fbeta",       type=float, default=0.5)
    p.add_argument("--limit",       type=int,   default=1024)
    p.add_argument("--n-uploads", type=int, default=4)
    p.add_argument("--n-measure", type=int, default=2)
    p.add_argument("--n-chunks",  type=int, default=4)
    p.add_argument("--encoder",        default="distilbert-base-uncased")
    p.add_argument("--dataset-config", default="toxicchat0124")
    p.add_argument("--embed-cache-dir", default="runs/emb_cache")
    p.add_argument("--out-dir",         default="noisy_results/checkpoints",
                   help="Where to save noisy checkpoints.")
    p.add_argument("--baseline-dir",    default="runs",
                   help="Where to find existing noiseless baseline checkpoints (for p=0 reuse).")
    p.add_argument("--output", default="noisy_results/csv/exp1_training_noise_sweep.csv")
    p.add_argument("--force-retrain", action="store_true",
                   help="Re-train even if the target checkpoint already exists.")
    p.add_argument("--limit-runs", type=int, default=None,
                   help="If set, only run the first N (p, seed) combos -- useful for smoke testing.")
    return p.parse_args()


if __name__ == "__main__":
    main()
