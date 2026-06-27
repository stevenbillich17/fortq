from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.embed import EmbeddingDataset
from src.metrics import compute_metrics
from src.train_emb import train_one
from src.eval_noisy import _load_checkpoint
from src.vqc_noisy import VQCBlockCLAQSNoisy

# ---------------------------------------------------------------------------
# Pre-registered configuration (do not modify after first run)
# ---------------------------------------------------------------------------

N_TRAIN_GRID = [32, 64, 128, 256, 512, 1024]
SEEDS        = [0, 1, 2]
EPOCHS       = 12          # matches control/noisy protocol
BATCH_SIZE   = 16
LR           = 1e-3
BOOT         = 2000
RNG          = np.random.default_rng(20260517)   # same seed as A1

# (model_type, noise_type, noise_p, ckpt_tag, group_label)
# ckpt_tag drives the checkpoint filename suffix; "" = no suffix.
MODEL_SPECS = [
    ("vqc-claqs",           "none",          0.0, "",     "vqc_noiseless"),
    ("vqc-claqs",           "depolarizing",  0.3, "p0.3", "vqc_p0.3"),
    ("vqc-claqs-classical", "none",          0.0, "",     "classical_control"),
    ("mlp",                 "none",          0.0, "",     "mlp"),
    ("linear",              "none",          0.0, "",     "linear"),
]

# Architecture — must match the existing A1 checkpoints exactly
ARCH = dict(
    encoder         = "distilbert-base-uncased",
    dataset_config  = "toxicchat0124",
    max_turns       = 1,
    max_tokens      = 128,
    proj_dim        = 32,     # for vqc-claqs auto-expands to n_chunks*2^n_qubits
    hidden_dim      = 8,
    n_qubits        = 8,
    q_layers        = 2,
    q_depth         = 3,
    focal_gamma     = 2.0,
    fbeta           = 0.5,
    n_uploads       = 4,
    n_measure       = 2,
    n_chunks        = 4,
    run_all         = False,
    run_amp         = False,
    run_full        = False,
)

# Paths
TRAIN_CACHE  = Path("runs/emb_cache/train_t1_tok128_lim1024.pt")
VAL_CACHE    = Path("runs/emb_cache/val_t1_tok128_lim1024.pt")
A1_CACHE_DIR = Path("noisy_results/A1/cache")
P1_DIR       = Path("noisy_results/p1")
CKPT_DIR     = P1_DIR / "checkpoints"
CSV_PATH     = P1_DIR / "csv" / "p1_results.csv"
COLS = [
    "n_train", "group", "model_type", "seed",
    "split", "auprc", "auprc_ci_lo", "auprc_ci_hi",
    "f1", "precision", "recall",
    "threshold_used", "ckpt", "git_sha", "timestamp",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _ckpt_path(n: int, model_type: str, ckpt_tag: str, seed: int) -> Path:
    tag  = f"_{ckpt_tag}" if ckpt_tag else ""
    name = f"emb_{model_type}{tag}_s{seed}.pt"
    return CKPT_DIR / f"n{n:04d}" / name


def _build_args(n: int, model_type: str, noise_type: str, noise_p: float,
                ckpt_tag: str) -> SimpleNamespace:
    """Build the args namespace that train_one expects."""
    d = dict(
        **ARCH,
        epochs      = EPOCHS,
        batch_size  = BATCH_SIZE,
        lr          = LR,
        limit       = n,
        seeds       = len(SEEDS),
        noise_type  = noise_type,
        noise_p     = noise_p,
        ckpt_tag    = ckpt_tag,
        out_dir     = str(CKPT_DIR / f"n{n:04d}"),
        embed_cache_dir = "runs/emb_cache",   # not used (we inject datasets directly)
    )
    return SimpleNamespace(**d)


class _SlicedDataset(EmbeddingDataset):
    """Wraps an EmbeddingDataset exposing only the first n rows."""
    def __init__(self, base: EmbeddingDataset, n: int) -> None:
        self.embeddings = base.embeddings[:n]
        self.labels     = base.labels[:n]


@torch.no_grad()
def _probs(model, emb: torch.Tensor, batch: int = 64) -> np.ndarray:
    out = []
    for s in range(0, emb.shape[0], batch):
        lg = model(emb[s:s + batch])
        out.extend(torch.softmax(lg, dim=-1)[:, 1].cpu().tolist())
    return np.asarray(out)


def _auprc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


def _build_model(ckpt_path: Path, device):
    """Reconstruct model; for p>0 vqc-claqs swap in the noisy block."""
    model, ckpt = _load_checkpoint(ckpt_path, device)
    cfg = ckpt["args"]
    tp  = float(cfg.get("noise_p", 0.0) or 0.0)
    if ckpt["model_type"] == "vqc-claqs" and tp > 0:
        nt = cfg.get("noise_type", "depolarizing") or "depolarizing"
        nb = VQCBlockCLAQSNoisy(
            n_qubits   = int(cfg.get("n_qubits", 8)),
            q_depth    = int(cfg.get("q_depth", 3)),
            n_chunks   = int(cfg.get("n_chunks", 4)),
            noise_type = nt, noise_p = tp,
        ).to(device)
        with torch.no_grad():
            nb.qlayer.weights.data.copy_(model.vqc.qlayer.weights.data)
        model.vqc = nb
        model.eval()
    return model, ckpt, tp


# ---------------------------------------------------------------------------
# Training phase
# ---------------------------------------------------------------------------

def run_training(n_values: list[int], skip_existing: bool = True) -> None:
    device = torch.device("cpu")

    assert TRAIN_CACHE.exists(), f"Missing: {TRAIN_CACHE}"
    assert VAL_CACHE.exists(),   f"Missing: {VAL_CACHE}"
    full_train_ds = EmbeddingDataset(TRAIN_CACHE)
    val_ds        = EmbeddingDataset(VAL_CACHE)
    print(f"[P1] Full train cache: {len(full_train_ds)} rows  "
          f"Val cache (fixed): {len(val_ds)} rows")

    for n in n_values:
        print(f"\n{'='*64}")
        print(f"  N_TRAIN = {n}")
        print(f"{'='*64}")
        train_ds = _SlicedDataset(full_train_ds, n)
        n_pos = sum(train_ds.get_labels())
        print(f"  Slice: {n} rows  pos={n_pos}  neg={n - n_pos}  "
              f"pos_rate={n_pos/n:.1%}")

        for (mt, nt, np_, tag, group) in MODEL_SPECS:
            for seed in SEEDS:
                cp = _ckpt_path(n, mt, tag, seed)
                if skip_existing and cp.exists():
                    print(f"  [skip] {cp.name} already exists")
                    continue

                print(f"\n  -- {group}  seed={seed}  N={n} --")
                args = _build_args(n, mt, nt, np_, tag)
                cp.parent.mkdir(parents=True, exist_ok=True)
                train_one(args, mt, train_ds, val_ds, device, seed)


# ---------------------------------------------------------------------------
# Evaluation phase
# ---------------------------------------------------------------------------

def run_evaluation() -> dict:
    """Evaluate all P1 checkpoints on PM held-out; return nested dict of probs."""
    device = torch.device("cpu")
    sha    = _git_sha()

    pm_files = sorted(glob.glob(str(A1_CACHE_DIR / "test_a1_pm_*.pt")))
    assert pm_files, "A1 PM cache missing — run scripts.a1_build_test_cache first"
    pm_ds  = EmbeddingDataset(pm_files[-1])
    pm_emb = pm_ds.embeddings.to(device)
    pm_y   = np.asarray(pm_ds.get_labels())
    print(f"\n[P1-eval] PM held-out: N={len(pm_y)} pos_rate={pm_y.mean():.4f}")

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = CSV_PATH.open("w", newline="", encoding="utf-8")
    w  = csv.DictWriter(fh, fieldnames=COLS); w.writeheader()

    # nested: probs_by[(n, group)] = list of prob arrays (one per seed)
    probs_by: dict[tuple, list] = {}

    for n in N_TRAIN_GRID:
        for (mt, nt, np_, tag, group) in MODEL_SPECS:
            for seed in SEEDS:
                cp = _ckpt_path(n, mt, tag, seed)
                if not cp.exists():
                    print(f"  [MISSING] {cp} — skipping")
                    continue

                model, ckpt, tp = _build_model(cp, device)
                thr = float(ckpt.get("val_threshold") or 0.5)

                p  = _probs(model, pm_emb)
                m  = compute_metrics(pm_y.tolist(), p.tolist(), threshold=thr, beta=0.5)

                # per-model CI
                vals = []
                n_pm = len(pm_y)
                for _ in range(BOOT):
                    b = RNG.integers(0, n_pm, n_pm)
                    if pm_y[b].sum() == 0:
                        continue
                    vals.append(_auprc(pm_y[b], p[b]))
                lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

                w.writerow({
                    "n_train": n, "group": group, "model_type": mt, "seed": seed,
                    "split": "pm_held_out",
                    "auprc": round(m.auprc, 6), "auprc_ci_lo": round(lo, 6),
                    "auprc_ci_hi": round(hi, 6),
                    "f1": round(m.f1, 6), "precision": round(m.precision, 6),
                    "recall": round(m.recall, 6),
                    "threshold_used": round(thr, 6),
                    "ckpt": cp.name, "git_sha": sha,
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                })
                probs_by.setdefault((n, group), []).append(p)
                del model

    fh.close()
    print(f"\n[P1] CSV -> {CSV_PATH}")
    return probs_by, pm_y


# ---------------------------------------------------------------------------
# Gap analysis + pre-registered verdict
# ---------------------------------------------------------------------------

def run_gap_analysis(probs_by: dict, pm_y: np.ndarray) -> None:
    print("\n" + "=" * 72)
    print("  P1 -- DR(N) CURVE  (vqc_noiseless - classical_control, PM held-out)")
    print("  Pre-registered verdict: supported if DR > 0, CI > 0, N <= 256,")
    print("  at >=2 consecutive small-N points with DR non-decreasing as N falls")
    print("=" * 72)

    header = f"  {'N':>6}  {'DR_noiseless':>13}  {'CI 95%':>20}  {'DR_p0.3':>10}  verdict"
    print(header)
    print("  " + "-" * 68)

    n_pm     = len(pm_y)
    gap_nz   = {}   # n -> (mean_gap, lo, hi)
    gap_p03  = {}

    for n in N_TRAIN_GRID:
        nz_list   = probs_by.get((n, "vqc_noiseless"),   [])
        ctrl_list = probs_by.get((n, "classical_control"), [])
        p03_list  = probs_by.get((n, "vqc_p0.3"),         [])

        if not nz_list or not ctrl_list:
            print(f"  {n:>6}  {'(missing data)':>12}")
            continue

        nz_mean  = np.mean([_auprc(pm_y, p) for p in nz_list])
        c_mean   = np.mean([_auprc(pm_y, p) for p in ctrl_list])
        d_nz     = nz_mean - c_mean
        d_p03    = (np.mean([_auprc(pm_y, p) for p in p03_list]) - c_mean
                    if p03_list else float("nan"))

        # Paired bootstrap for Delta_noiseless
        bd = []
        for _ in range(BOOT):
            b  = RNG.integers(0, n_pm, n_pm)
            if pm_y[b].sum() == 0:
                continue
            c  = np.mean([_auprc(pm_y[b], pr[b]) for pr in ctrl_list])
            bd.append(np.mean([_auprc(pm_y[b], pr[b]) for pr in nz_list]) - c)
        lo, hi = np.percentile(bd, [2.5, 97.5])

        gap_nz[n]  = (d_nz, lo, hi)
        gap_p03[n] = d_p03

        sig = "**sig**" if lo > 0 else ("n.s." if hi > 0 else "**quantum worse**")
        ci_str = f"[{lo:+.4f}, {hi:+.4f}]"
        print(f"  {n:>6}  {d_nz:>+12.4f}  {ci_str:>20}  {d_p03:>+10.4f}  {sig}")

    # Overall verdict
    small_n     = [n for n in N_TRAIN_GRID if n <= 256]
    supported_n = [n for n in small_n
                   if n in gap_nz and gap_nz[n][1] > 0]   # CI lo > 0
    trend_ok    = _check_monotone([gap_nz[n][0] for n in reversed(N_TRAIN_GRID)
                                   if n in gap_nz])        # increasing as N falls

    print("\n" + "=" * 72)
    print("  PRE-REGISTERED VERDICT (P1 phase_3_research.md sec 2)")
    print("  H: quantum degrades more gracefully (DR > 0 with CI > 0 at small N)")
    print(f"  Small-N points (N ≤ 256) with CI excluding 0: {supported_n}")
    print(f"  Monotone trend (DeltaR increases as N falls): {'YES' if trend_ok else 'NO'}")
    if len(supported_n) >= 2 and trend_ok:
        print("\n  -> H SUPPORTED: quantum shows genuine data-efficiency advantage.")
        print("     Report as a positive finding; strengthens the thesis.")
    elif supported_n:
        print(f"\n  -> H PARTIALLY SUPPORTED at {supported_n} but trend not "
              "monotone or only 1 point.")
        print("     Report carefully; evidence is weak — do not overclaim.")
    else:
        print("\n  -> H NOT SUPPORTED: DeltaR ≤ 0 or CI straddles 0 at all small N.")
        print("     Extends the negative onto the data-efficiency axis.")
        print("     Directly replicates Bowles et al. (2024) data-efficiency in QNLP.")
    print("=" * 72)

    # Full table: mean AUPRC per group per N
    print("\n  Mean PM-AUPRC per group:")
    groups_display = [
        ("vqc_noiseless",    "vqc_noiseless"),
        ("vqc_p0.3",         "vqc_p0.3"),
        ("classical_control","classical_ctrl"),
        ("linear",           "linear"),
        ("mlp",              "mlp"),
    ]
    header2 = f"  {'N':>6}" + "".join(f"  {g[1]:>15}" for g in groups_display)
    print(header2)
    for n in N_TRAIN_GRID:
        row = f"  {n:>6}"
        for (group, _) in groups_display:
            lst = probs_by.get((n, group), [])
            if lst:
                mean_auprc = np.mean([_auprc(pm_y, p) for p in lst])
                row += f"  {mean_auprc:>15.4f}"
            else:
                row += f"  {'(miss)':>15}"
        print(row)


def _check_monotone(vals: list[float]) -> bool:
    """True if vals is roughly non-decreasing (allows one reversal < 0.005)."""
    if len(vals) < 2:
        return True
    violations = sum(1 for a, b in zip(vals, vals[1:]) if b < a - 0.005)
    return violations == 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P1 data-efficiency study")
    p.add_argument("--eval-only", action="store_true",
                   help="Skip training; only evaluate existing P1 checkpoints")
    p.add_argument("--no-skip", action="store_true",
                   help="Retrain even if checkpoint already exists")
    p.add_argument("--n-values", type=int, nargs="+", default=N_TRAIN_GRID,
                   help="Subset of N_TRAIN_GRID to process (default: all)")
    p.add_argument("--skip-noisy", action="store_true",
                   help="Skip vqc_p0.3 (slow default.mixed) to speed up the run")
    return p.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()

    global MODEL_SPECS
    if args.skip_noisy:
        MODEL_SPECS = [m for m in MODEL_SPECS if m[4] != "vqc_p0.3"]
        print("[P1] --skip-noisy: excluding vqc_p0.3 from this run")

    if not args.eval_only:
        run_training(
            n_values      = sorted(set(args.n_values)),
            skip_existing = not args.no_skip,
        )

    probs_by, pm_y = run_evaluation()
    run_gap_analysis(probs_by, pm_y)


if __name__ == "__main__":
    main()
