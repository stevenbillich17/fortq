"""
Qubit sweep experiment — evaluate.py

Outputs:
  results/qubits_sweep_eval.csv 
  results/qubits_sweep_stats.csv  

Run:
  venv\\Scripts\\python.exe -m experiment_multiple_model_qubits_sweep.evaluate
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from src.embed import EmbeddingDataset
from src.metrics import compute_metrics
from src.model_emb import EmbeddingClassifier

from experiment_multiple_models.onnx_encoders import ENCODERS
from experiment_multiple_model_qubits_sweep.train import (
    CKPT_DIR, PARENT_CKPT, QUBIT_SWEEP, ENCODER_HEADS, RESULTS_DIR,
    CACHE_DIR, _ckpt_name, _parent_ckpt,
)

EVAL_CSV  = RESULTS_DIR / "qubits_sweep_eval.csv"
STATS_CSV = RESULTS_DIR / "qubits_sweep_stats.csv"

BOOT = 2000
PERM = 2000
RNG  = np.random.default_rng(20260526)

EVAL_COLS = [
    "encoder", "group", "model", "n_qubits", "eff_proj_dim", "seed",
    "split", "test_set", "n", "pos_rate",
    "auprc", "f1", "precision", "recall", "ece", "brier",
    "threshold_used", "ckpt", "git_sha", "timestamp",
]

STATS_COLS = [
    "encoder", "head", "comparison",
    "n_qubits_a", "n_qubits_b",
    "split", "n_seeds",
    "mean_a", "mean_b", "delta",
    "boot_ci_lo", "boot_ci_hi", "perm_p", "cohens_dz",
    "verdict", "git_sha", "timestamp",
]


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _find_cache(encoder: str, prefix: str) -> Path:
    matches = sorted(glob.glob(str(CACHE_DIR / encoder / f"{prefix}_*.pt")))
    if not matches:
        raise FileNotFoundError(f"no cache: encoder={encoder} prefix={prefix}")
    return Path(matches[-1])


def _load_ckpt(path: Path):
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def _find_ckpt(model_type: str, encoder: str, n_qubits: int, seed: int) -> Path:
    if n_qubits == 8:
        return _parent_ckpt(model_type, encoder, seed)
    return CKPT_DIR / _ckpt_name(model_type, encoder, n_qubits, seed)


def _bootstrap_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    deltas = []
    for _ in range(BOOT):
        idx = RNG.integers(0, len(a), len(a))
        deltas.append(
            average_precision_score(a[idx, 0], a[idx, 1]) -
            average_precision_score(b[idx, 0], b[idx, 1])
        )
    arr = np.array(deltas)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _perm_p(a: np.ndarray, b: np.ndarray) -> float:
    obs = (average_precision_score(a[:, 0], a[:, 1]) -
           average_precision_score(b[:, 0], b[:, 1]))
    count = 0
    for _ in range(PERM):
        swap = RNG.random(len(a)) > 0.5
        ya = np.where(swap, b[:, 0], a[:, 0])
        pa = np.where(swap, b[:, 1], a[:, 1])
        yb = np.where(swap, a[:, 0], b[:, 0])
        pb = np.where(swap, a[:, 1], b[:, 1])
        d  = average_precision_score(ya, pa) - average_precision_score(yb, pb)
        if abs(d) >= abs(obs):
            count += 1
    return (count + 1) / (PERM + 1)


def _cohens_dz(vals: list[float]) -> float:
    import math
    if len(vals) < 2:
        return float("nan")
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    return m / s if s > 0 else float("nan")


def _verdict(ci_lo: float, ci_hi: float, dz: float) -> str:
    import math
    if math.isnan(ci_lo):
        return "insufficient data"
    if ci_lo > 0 and abs(dz) >= 0.5:
        return "A better (CI+dz)"
    if ci_hi < 0 and abs(dz) >= 0.5:
        return "B better (CI+dz)"
    return "tied"


def main() -> None:
    import math
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sha = _git_sha()
    ts  = dt.datetime.now().isoformat(timespec="seconds")

    fh_eval  = EVAL_CSV.open("w", newline="", encoding="utf-8")
    fh_stats = STATS_CSV.open("w", newline="", encoding="utf-8")
    w_eval   = csv.DictWriter(fh_eval,  fieldnames=EVAL_COLS)
    w_stats  = csv.DictWriter(fh_stats, fieldnames=STATS_COLS)
    w_eval.writeheader()
    w_stats.writeheader()

    # probs[encoder][model_type][n_qubits][seed] = {"pm": arr, "nat": arr}
    probs: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    for enc_name, head_specs in ENCODER_HEADS.items():
        print(f"\n[qubits_sweep/eval] === {enc_name} ===")
        try:
            pm_cache  = _find_cache(enc_name, "test_pm")
            nat_cache = _find_cache(enc_name, "test_nat")
            val_cache = _find_cache(enc_name, "val")
        except FileNotFoundError as e:
            print(f"  !! {e}")
            continue

        pm_ds  = EmbeddingDataset(pm_cache)
        nat_ds = EmbeddingDataset(nat_cache)
        val_ds = EmbeddingDataset(val_cache)

        pm_loader  = DataLoader(pm_ds,  batch_size=256)
        nat_loader = DataLoader(nat_ds, batch_size=256)
        val_loader = DataLoader(val_ds, batch_size=256)

        for model_type, group in head_specs:
            for n_qubits in QUBIT_SWEEP:
                eff_proj_dim = 2 ** n_qubits
                for seed in range(3):
                    ckpt_path = _find_ckpt(model_type, enc_name, n_qubits, seed)
                    ckpt = _load_ckpt(ckpt_path)
                    if ckpt is None:
                        print(f"  [MISS] {ckpt_path.name}")
                        continue

                    d_enc = ENCODERS[enc_name].d_enc
                    model = EmbeddingClassifier(
                        bert_dim=d_enc, proj_dim=eff_proj_dim, hidden_dim=8,
                        n_qubits=n_qubits, q_layers=8, q_depth=8,
                        model_type=model_type, n_uploads=4, n_measure=2,
                        n_chunks=1, noise_type="none", noise_p=0.0,
                    )
                    model.load_state_dict(ckpt["model_state_dict"])
                    model.eval()

                    thr = ckpt["val_threshold"]

                    def _infer(loader):
                        labs, pbs = [], []
                        with torch.no_grad():
                            for batch in loader:
                                logits = model(batch["embedding"])
                                pb = torch.softmax(logits, -1)[:, 1]
                                labs.extend(batch["label"].tolist())
                                pbs.extend(pb.tolist())
                        return labs, pbs

                    def _eval_split(loader, test_set: str):
                        labs, pbs = _infer(loader)
                        m = compute_metrics(labs, pbs, threshold=thr, beta=0.5)
                        pos_rate = sum(labs) / len(labs) if labs else 0.0
                        split = "test" if test_set in ("pm", "nat") else "val"
                        return dict(
                            encoder=enc_name, group=group, model=model_type,
                            n_qubits=n_qubits, eff_proj_dim=eff_proj_dim, seed=seed,
                            split=split,
                            test_set=test_set if test_set in ("pm", "nat") else "",
                            n=len(labs), pos_rate=round(pos_rate, 4),
                            auprc=round(m.auprc, 6),
                            f1=round(m.f1, 6), precision=round(m.precision, 6),
                            recall=round(m.recall, 6),
                            ece=round(m.ece, 6), brier=round(m.brier, 6),
                            threshold_used=round(thr, 6),
                            ckpt=ckpt_path.name, git_sha=sha, timestamp=ts,
                        ), labs, pbs

                    val_row, _, _      = _eval_split(val_loader, "val")
                    pm_row,  pm_l, pm_p  = _eval_split(pm_loader,  "pm")
                    nat_row, nat_l, nat_p = _eval_split(nat_loader, "nat")

                    for row in (val_row, pm_row, nat_row):
                        w_eval.writerow(row)
                    fh_eval.flush()

                    probs[enc_name][model_type][n_qubits][seed] = {
                        "pm":  np.array(list(zip(pm_l,  pm_p))),
                        "nat": np.array(list(zip(nat_l, nat_p))),
                    }
                    print(f"  q{n_qubits}  {enc_name:<24} {model_type:<22} s{seed} "
                          f"val={val_row['auprc']:.4f}  "
                          f"pm={pm_row['auprc']:.4f}  "
                          f"nat={nat_row['auprc']:.4f}")

    # -----------------------------------------------------------------------
    # Stats
    # -----------------------------------------------------------------------
    print("\n[qubits_sweep/eval] computing statistics...")

    def _mean_and_seeds(enc, head, n_qubits, split="pm"):
        per_seed = probs[enc][head][n_qubits]
        vals = []
        for seed_data in per_seed.values():
            arr = seed_data[split]
            if arr is not None and len(arr) > 0:
                vals.append(average_precision_score(arr[:, 0], arr[:, 1]))
        mean = sum(vals) / len(vals) if vals else float("nan")
        return mean, vals

    def _concat_seeds(enc, head, n_qubits, split="pm"):
        parts = []
        for seed_data in probs[enc][head][n_qubits].values():
            arr = seed_data[split]
            if arr is not None and len(arr) > 0:
                parts.append(arr)
        return np.concatenate(parts) if parts else None

    def _write_stat(*, enc, head, comparison, qa, qb, split,
                    seeds_a, seeds_b, mean_a, mean_b, arr_a, arr_b):
        if len(seeds_a) < 2 or len(seeds_b) < 2 or arr_a is None or arr_b is None:
            return
        try:
            ci_lo, ci_hi = _bootstrap_ci(arr_a, arr_b)
            p_val = _perm_p(arr_a, arr_b)
        except Exception:
            ci_lo = ci_hi = p_val = float("nan")
        delta = mean_a - mean_b
        dz = _cohens_dz([a - b for a, b in zip(seeds_a, seeds_b)])
        verdict = _verdict(ci_lo, ci_hi, dz)
        w_stats.writerow({
            "encoder": enc, "head": head, "comparison": comparison,
            "n_qubits_a": qa, "n_qubits_b": qb,
            "split": split, "n_seeds": len(seeds_a),
            "mean_a": round(mean_a, 6) if not math.isnan(mean_a) else "",
            "mean_b": round(mean_b, 6) if not math.isnan(mean_b) else "",
            "delta":  round(delta, 6)  if not math.isnan(delta)  else "",
            "boot_ci_lo": round(ci_lo, 6) if not math.isnan(ci_lo) else "",
            "boot_ci_hi": round(ci_hi, 6) if not math.isnan(ci_hi) else "",
            "perm_p": round(p_val, 6)  if not math.isnan(p_val)  else "",
            "cohens_dz": round(dz, 4)  if not math.isnan(dz)     else "",
            "verdict": verdict, "git_sha": sha, "timestamp": ts,
        })

    for enc_name, head_specs in ENCODER_HEADS.items():
        for model_type, group in head_specs:
            # 1. Δ_qubit: each q vs the q=8 baseline
            mean_8, seeds_8 = _mean_and_seeds(enc_name, model_type, 8)
            arr_8 = _concat_seeds(enc_name, model_type, 8)
            for split in ("pm", "nat"):
                mean_8, seeds_8 = _mean_and_seeds(enc_name, model_type, 8, split)
                arr_8 = _concat_seeds(enc_name, model_type, 8, split)
                for n_qubits in [q for q in QUBIT_SWEEP if q != 8]:
                    mean_q, seeds_q = _mean_and_seeds(enc_name, model_type, n_qubits, split)
                    arr_q = _concat_seeds(enc_name, model_type, n_qubits, split)
                    _write_stat(
                        enc=enc_name, head=model_type,
                        comparison=f"q{n_qubits}_vs_q8",
                        qa=n_qubits, qb=8, split=split,
                        seeds_a=seeds_q, seeds_b=seeds_8,
                        mean_a=mean_q, mean_b=mean_8,
                        arr_a=arr_q, arr_b=arr_8,
                    )

        # 2. Δ_PM per qubit count: best quantum vs C1 at each q
        c1_heads = [mt for mt, _ in head_specs if mt == "vqc-claqs-classical"]
        quantum_heads = [mt for mt, _ in head_specs if mt != "vqc-claqs-classical"]
        if not c1_heads:
            continue
        for q_head in quantum_heads:
            for n_qubits in QUBIT_SWEEP:
                for split in ("pm", "nat"):
                    mean_q, seeds_q = _mean_and_seeds(enc_name, q_head, n_qubits, split)
                    mean_c, seeds_c = _mean_and_seeds(enc_name, "vqc-claqs-classical",
                                                      n_qubits, split)
                    arr_q = _concat_seeds(enc_name, q_head, n_qubits, split)
                    arr_c = _concat_seeds(enc_name, "vqc-claqs-classical", n_qubits, split)
                    _write_stat(
                        enc=enc_name, head=f"{q_head}_vs_C1",
                        comparison=f"matched_control_q{n_qubits}",
                        qa=n_qubits, qb=n_qubits, split=split,
                        seeds_a=seeds_q, seeds_b=seeds_c,
                        mean_a=mean_q, mean_b=mean_c,
                        arr_a=arr_q, arr_b=arr_c,
                    )

        fh_stats.flush()

    fh_eval.close()
    fh_stats.close()
    print(f"\n[qubits_sweep/eval] EVAL  -> {EVAL_CSV}")
    print(f"[qubits_sweep/eval] STATS -> {STATS_CSV}")


if __name__ == "__main__":
    main()
