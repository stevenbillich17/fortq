
from __future__ import annotations

import argparse
import csv
import datetime as dt
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

from experiment_multiple_models.onnx_encoders import ENCODERS
from experiment_multiple_models.train import MODEL_SPECS, _find_cache, _train_args
from src.embed import EmbeddingDataset
from src.eval_noisy import _load_checkpoint
from src.metrics import compute_metrics
from src.train_emb import train_one

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = Path("experiment_multiple_models")
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
CKPT_KFOLD_DIR = ROOT / "checkpoints_kfold"

CV_CSV = RESULTS_DIR / "kfold_cv_results.csv"
SUMMARY_CSV = RESULTS_DIR / "kfold_summary.csv"
MATCHED_CSV = RESULTS_DIR / "kfold_matched_control.csv"

# ---------------------------------------------------------------------------
# Constants (mirror evaluate.py)
# ---------------------------------------------------------------------------

BOOT = 2000
PERM = 2000
RNG = np.random.default_rng(20260601)

STRICT_MATCHED_QUANTUM = "vqc-claqs"   # Q3 — strict matched-control comparator
CLASSICAL_CONTROL = "vqc-claqs-classical"  # C1
QUANTUM_HEADS = ["qnn", "vqc-amp", "vqc-claqs", "vqc", "qlstm-amp"]

# MobileBERT is degenerate as a frozen extractor (README §12.6); skip.
SKIP_ENCODERS: set[str] = {"mobilebert_onnx"}

# Fold random state — fixed so fold splits are reproducible across runs.
FOLD_SEED = 20260601

# ---------------------------------------------------------------------------
# CSV column definitions
# ---------------------------------------------------------------------------

CV_COLS = [
    "encoder", "group", "model", "seed", "fold", "split",
    "n_train_fold", "n_val_fold", "val_pos_rate",
    "n_test", "test_pos_rate",
    "auprc", "f1", "precision", "recall", "ece", "brier",
    "threshold_used", "ckpt", "git_sha", "timestamp",
]

SUMMARY_COLS = [
    "encoder", "group", "model", "n_seeds", "n_folds",
    "cv_auprc_mean", "cv_auprc_std",
    "pm_auprc_mean", "pm_auprc_std",
    "nat_auprc_mean", "nat_auprc_std",
    "git_sha", "timestamp",
]

MATCHED_COLS = [
    "encoder", "quantum_head", "split", "n_obs",
    "mean_q", "mean_c", "delta_auprc",
    "boot_ci_lo", "boot_ci_hi", "perm_p_two_sided", "cohens_dz",
    "bonf_alpha_strict", "bonf_pass_strict",
    "bonf_alpha_full", "bonf_pass_full",
    "holm_rank_strict", "holm_pass_strict",
    "holm_rank_full", "holm_pass_full",
    "verdict", "git_sha", "timestamp",
]


# ---------------------------------------------------------------------------
# Fold dataset
# ---------------------------------------------------------------------------

class FoldSubset(Dataset):
    """Slice of an EmbeddingDataset selected by integer fold indices.

    Wraps EmbeddingDataset tensors directly (no copy of the underlying cache)
    and exposes the same get_labels() interface that train_one() expects.
    """

    def __init__(self, base: EmbeddingDataset, indices: np.ndarray) -> None:
        idx = torch.tensor(indices, dtype=torch.long)
        self.embeddings: torch.Tensor = base.embeddings[idx]  # [N_fold, turns, d_enc]
        self.labels: torch.Tensor = base.labels[idx]          # [N_fold]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"embedding": self.embeddings[i], "label": self.labels[i]}

    def get_labels(self) -> list[int]:
        return self.labels.tolist()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _ckpt_name(model_type: str, encoder: str, seed: int, fold: int) -> str:
    """Matches train_one's naming: emb_{model_type}_{ckpt_tag}_s{seed}.pt
    where ckpt_tag = 'kf_{encoder}_f{fold}'.
    """
    return f"emb_{model_type}_kf_{encoder}_f{fold}_s{seed}.pt"


@torch.no_grad()
def _probs(model, embeds: torch.Tensor, batch: int = 64) -> np.ndarray:
    out: list[float] = []
    for s in range(0, embeds.shape[0], batch):
        lg = model(embeds[s:s + batch])
        out.extend(torch.softmax(lg, dim=-1)[:, 1].cpu().tolist())
    return np.asarray(out)


def _auprc(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p))


def _paired_bootstrap_gap(
    y: np.ndarray, Pq: list[np.ndarray], Pc: list[np.ndarray]
) -> tuple[float, float, float]:
    """Paired bootstrap 95 % CI on mean(Q) - mean(C) AUPRC across observations."""
    n = len(y)
    diffs: list[float] = []
    for _ in range(BOOT):
        b = RNG.integers(0, n, n)
        if y[b].sum() == 0:
            continue
        mq = float(np.mean([_auprc(y[b], p[b]) for p in Pq]))
        mc = float(np.mean([_auprc(y[b], p[b]) for p in Pc]))
        diffs.append(mq - mc)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def _paired_row_permutation(
    y: np.ndarray, Pq: list[np.ndarray], Pc: list[np.ndarray]
) -> tuple[float, float]:
    """Paired row-permutation p-value on mean AUPRC gap, two-sided."""
    n = len(y)
    n_obs = len(Pq)
    mq0 = float(np.mean([_auprc(y, p) for p in Pq]))
    mc0 = float(np.mean([_auprc(y, p) for p in Pc]))
    observed = mq0 - mc0
    abs_obs = abs(observed)
    Pq_arr = np.stack(Pq, axis=0)  # [n_obs, n]
    Pc_arr = np.stack(Pc, axis=0)
    null_abs: list[float] = []
    for _ in range(PERM):
        swap = RNG.integers(0, 2, n).astype(bool)
        Pq_p = np.where(swap[None, :], Pc_arr, Pq_arr)
        Pc_p = np.where(swap[None, :], Pq_arr, Pc_arr)
        mq = float(np.mean([_auprc(y, Pq_p[s]) for s in range(n_obs)]))
        mc = float(np.mean([_auprc(y, Pc_p[s]) for s in range(n_obs)]))
        null_abs.append(abs(mq - mc))
    p_val = (np.sum(np.array(null_abs) >= abs_obs) + 1) / (PERM + 1)
    return observed, float(p_val)


def _cohens_dz(diffs: list[float]) -> float:
    d = np.asarray(diffs, dtype=float)
    if d.size < 2:
        return float("nan")
    sd = float(d.std(ddof=1))
    if sd == 0:
        return float("inf") if d.mean() != 0 else 0.0
    return float(d.mean() / sd)


def _holm_step_down(
    p_values: list[float], alpha: float = 0.05
) -> tuple[list[int], list[bool]]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    rank = [0] * m
    passes = [False] * m
    failed = False
    for k, idx in enumerate(order, start=1):
        rank[idx] = k
        if not failed and p_values[idx] <= alpha / (m - k + 1):
            passes[idx] = True
        else:
            failed = True
    return rank, passes


def _print_imbalance_report(
    encoders: list[str], train_caches: dict[str, EmbeddingDataset]
) -> None:
    print("\n========== DATA IMBALANCE REPORT ==========")
    print(f"  {'encoder':<25} {'N':>6} {'pos':>5} {'pos_rate':>10}")
    print("  " + "-" * 50)
    for enc in encoders:
        if enc not in train_caches:
            continue
        y = np.array(train_caches[enc].get_labels())
        print(f"  {enc:<25} {len(y):>6} {int(y.sum()):>5} {y.mean():>10.4f}")
    print()
    print("  Fixed val set (evaluate.py):  44.15 % pos (PM-matched, inflated ~2x)")
    print("  NAT held-out:                  5.91 % pos (natural distribution)")
    print("  StratifiedKFold preserves each encoder's actual train pos rate per fold.")
    print("=" * 48)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="StratifiedKFold CV evaluator for the multi-encoder × head experiment."
    )
    ap.add_argument(
        "--encoders", nargs="+",
        default=[e for e in ENCODERS if e not in SKIP_ENCODERS],
        help="Encoders to run (default: all except mobilebert_onnx).",
    )
    ap.add_argument(
        "--heads", nargs="+",
        default=[m for m, _ in MODEL_SPECS],
        help="Heads to run (default: all 8).",
    )
    ap.add_argument("--seeds", type=int, default=1,
                    help="Number of random seeds (default 1; use 3 for thesis rigor).")
    ap.add_argument("--folds", type=int, default=5,
                    help="Number of stratified folds (default 5).")
    ap.add_argument("--epochs", type=int, default=12,
                    help="Training epochs per fold (default 12).")
    ap.add_argument("--skip-exists", dest="skip_exists", action="store_true", default=True,
                    help="Skip existing fold checkpoints (default: True, resumable).")
    ap.add_argument("--no-skip-exists", dest="skip_exists", action="store_false",
                    help="Force retrain even if checkpoint exists.")
    cli = ap.parse_args()

    device = torch.device("cpu")
    sha = _git_sha()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_KFOLD_DIR.mkdir(parents=True, exist_ok=True)

    encoders = [e for e in cli.encoders if e in ENCODERS and e not in SKIP_ENCODERS]
    head_specs = [(m, g) for m, g in MODEL_SPECS if m in set(cli.heads)]

    print(f"[kfold] encoders  = {encoders}")
    print(f"[kfold] heads     = {[m for m, _ in head_specs]}")
    print(f"[kfold] seeds={cli.seeds}  folds={cli.folds}  epochs={cli.epochs}")
    print(f"[kfold] skip_exists={cli.skip_exists}")

    # ---- load train + held-out caches ----------------------------------------
    train_caches: dict[str, EmbeddingDataset] = {}
    held_out: dict[str, dict[str, tuple[torch.Tensor, np.ndarray]]] = defaultdict(dict)

    for enc_name in encoders:
        try:
            train_path = _find_cache(enc_name, "train")
            pm_path = _find_cache(enc_name, "test_pm")
            nat_path = _find_cache(enc_name, "test_nat")
        except FileNotFoundError as e:
            print(f"[kfold] !! skip encoder={enc_name}: {e}")
            continue
        train_caches[enc_name] = EmbeddingDataset(train_path)
        for tag, path in [("pm", pm_path), ("nat", nat_path)]:
            ds = EmbeddingDataset(path)
            y = np.array(ds.get_labels())
            held_out[enc_name][tag] = (ds.embeddings.to(device), y)
            print(f"[kfold] {enc_name}/{tag}: N={len(y)} pos_rate={y.mean():.4f}")

    active_encoders = [e for e in encoders if e in train_caches]
    _print_imbalance_report(active_encoders, train_caches)

    # probs[enc][group][(seed, fold)][split] = np.ndarray of shape [N_test]
    all_probs: dict[str, dict[str, dict[tuple, dict[str, np.ndarray]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    all_labels: dict[str, dict[str, np.ndarray]] = {
        enc: {tag: held_out[enc][tag][1] for tag in held_out[enc]}
        for enc in held_out
    }

    # per (encoder, head): list of (cv_auprc, pm_auprc, nat_auprc) across folds x seeds
    agg: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    # ---- open CV CSV (write header once) -------------------------------------
    cv_fh = CV_CSV.open("w", newline="", encoding="utf-8")
    cv_w = csv.DictWriter(cv_fh, fieldnames=CV_COLS)
    cv_w.writeheader()

    t_global = time.time()

    try:
        for enc_name in active_encoders:
            base_ds = train_caches[enc_name]
            y_all = np.array(base_ds.get_labels())
            d_enc = ENCODERS[enc_name].d_enc

            print(f"\n[kfold] === encoder={enc_name}  N={len(y_all)}  "
                  f"pos={int(y_all.sum())}  pos_rate={y_all.mean():.4f} ===")

            skf = StratifiedKFold(n_splits=cli.folds, shuffle=True,
                                  random_state=FOLD_SEED)
            fold_splits = list(skf.split(np.zeros(len(y_all)), y_all))

            for model_type, group in head_specs:
                args = _train_args(d_enc, cli.epochs)
                args.model_type = model_type

                for seed in range(cli.seeds):
                    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):

                        ckpt_path = CKPT_KFOLD_DIR / _ckpt_name(
                            model_type, enc_name, seed, fold_idx
                        )

                        fold_train_ds = FoldSubset(base_ds, train_idx)
                        fold_val_ds = FoldSubset(base_ds, val_idx)
                        y_val = np.array(fold_val_ds.get_labels())

                        print(
                            f"\n[kfold] {enc_name}  {model_type}  "
                            f"s{seed}  fold{fold_idx}  "
                            f"train_n={len(train_idx)}  val_n={len(val_idx)}  "
                            f"val_pos={y_val.mean():.4f}"
                        )

                        if ckpt_path.exists() and cli.skip_exists:
                            print(f"[kfold] SKIP {ckpt_path.name} (exists)")
                            model, ckpt_dict = _load_checkpoint(ckpt_path, device)
                            thr = float(ckpt_dict.get("val_threshold", 0.5))
                            cv_auprc = float(ckpt_dict.get("best_auprc", float("nan")))
                        else:
                            # ckpt_tag encodes fold so train_one's filename is unique.
                            args.ckpt_tag = f"kf_{enc_name}_f{fold_idx}"
                            args.out_dir = str(CKPT_KFOLD_DIR)
                            t0 = time.time()
                            result = train_one(
                                args, model_type, fold_train_ds, fold_val_ds,
                                device, seed
                            )
                            elapsed = time.time() - t0
                            thr = result.threshold
                            cv_auprc = result.best_auprc
                            print(
                                f"[kfold] DONE  cv_auprc={cv_auprc:.4f}  "
                                f"{elapsed / 60:.2f} min"
                            )
                            model, ckpt_dict = _load_checkpoint(ckpt_path, device)

                        # -- CV val row --
                        fold_val_emb = fold_val_ds.embeddings.to(device)
                        p_val = _probs(model, fold_val_emb)
                        m_val = compute_metrics(
                            y_val.tolist(), p_val.tolist(), threshold=thr, beta=0.5
                        )
                        agg[(enc_name, group)]["cv"].append(m_val.auprc)
                        _ts = dt.datetime.now().isoformat(timespec="seconds")
                        cv_w.writerow({
                            "encoder": enc_name, "group": group,
                            "model": model_type, "seed": seed, "fold": fold_idx,
                            "split": "cv_val",
                            "n_train_fold": len(train_idx), "n_val_fold": len(val_idx),
                            "val_pos_rate": round(float(y_val.mean()), 4),
                            "n_test": "", "test_pos_rate": "",
                            "auprc": round(m_val.auprc, 6),
                            "f1": round(m_val.f1, 6),
                            "precision": round(m_val.precision, 6),
                            "recall": round(m_val.recall, 6),
                            "ece": round(m_val.ece, 6),
                            "brier": round(m_val.brier, 6),
                            "threshold_used": round(thr, 6),
                            "ckpt": ckpt_path.name,
                            "git_sha": sha, "timestamp": _ts,
                        })

                        # -- PM + NAT rows --
                        for tag in ("pm", "nat"):
                            emb_test, y_test = held_out[enc_name][tag]
                            p_test = _probs(model, emb_test)
                            m_test = compute_metrics(
                                y_test.tolist(), p_test.tolist(), threshold=thr, beta=0.5
                            )
                            all_probs[enc_name][group][(seed, fold_idx)][tag] = p_test
                            agg[(enc_name, group)][tag].append(m_test.auprc)
                            cv_w.writerow({
                                "encoder": enc_name, "group": group,
                                "model": model_type, "seed": seed, "fold": fold_idx,
                                "split": f"test_{tag}",
                                "n_train_fold": len(train_idx), "n_val_fold": len(val_idx),
                                "val_pos_rate": round(float(y_val.mean()), 4),
                                "n_test": len(y_test),
                                "test_pos_rate": round(float(y_test.mean()), 4),
                                "auprc": round(m_test.auprc, 6),
                                "f1": round(m_test.f1, 6),
                                "precision": round(m_test.precision, 6),
                                "recall": round(m_test.recall, 6),
                                "ece": round(m_test.ece, 6),
                                "brier": round(m_test.brier, 6),
                                "threshold_used": round(thr, 6),
                                "ckpt": ckpt_path.name,
                                "git_sha": sha, "timestamp": _ts,
                            })

                        cv_fh.flush()
                        del model
    finally:
        cv_fh.close()

    # ---- summary CSV ---------------------------------------------------------
    ts = dt.datetime.now().isoformat(timespec="seconds")
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as sfh:
        sw = csv.DictWriter(sfh, fieldnames=SUMMARY_COLS)
        sw.writeheader()
        for (enc_name, group), buckets in agg.items():
            model_type = next((m for m, g in MODEL_SPECS if g == group), group)
            cv_vals = buckets.get("cv", [])
            pm_vals = buckets.get("pm", [])
            nat_vals = buckets.get("nat", [])
            sw.writerow({
                "encoder": enc_name, "group": group, "model": model_type,
                "n_seeds": cli.seeds, "n_folds": cli.folds,
                "cv_auprc_mean": round(float(np.mean(cv_vals)), 6) if cv_vals else "",
                "cv_auprc_std":  round(float(np.std(cv_vals, ddof=1)), 6) if len(cv_vals) > 1 else "",
                "pm_auprc_mean": round(float(np.mean(pm_vals)), 6) if pm_vals else "",
                "pm_auprc_std":  round(float(np.std(pm_vals, ddof=1)), 6) if len(pm_vals) > 1 else "",
                "nat_auprc_mean": round(float(np.mean(nat_vals)), 6) if nat_vals else "",
                "nat_auprc_std":  round(float(np.std(nat_vals, ddof=1)), 6) if len(nat_vals) > 1 else "",
                "git_sha": sha, "timestamp": ts,
            })

    # ---- matched-control triangulation (PM + NAT) ----------------------------
    ctrl_group = next((g for m, g in MODEL_SPECS if m == CLASSICAL_CONTROL), None)
    if ctrl_group is None:
        print("[kfold] WARNING: classical control not in head_specs — skipping triangulation.")
    else:
        alpha = 0.05
        # Collect (key, p) pairs for Bonferroni / Holm corrections.
        p_strict: list[tuple[str, float]] = []  # Q3 vs C1 per encoder
        p_full: list[tuple[str, float]] = []    # all Q* vs C1
        rows: list[dict] = []

        for enc_name in all_probs:
            if ctrl_group not in all_probs[enc_name]:
                continue
            for q_model in QUANTUM_HEADS:
                q_group = next((g for m, g in MODEL_SPECS if m == q_model), None)
                if q_group is None or q_group not in all_probs[enc_name]:
                    continue
                for split in ("pm", "nat"):
                    # Gather matched (seed, fold) pairs present in both arms.
                    obs_q = {k for k, v in all_probs[enc_name][q_group].items() if split in v}
                    obs_c = {k for k, v in all_probs[enc_name][ctrl_group].items() if split in v}
                    common = sorted(obs_q & obs_c)
                    if not common:
                        continue
                    y = all_labels[enc_name][split]
                    Pq = [all_probs[enc_name][q_group][k][split] for k in common]
                    Pc = [all_probs[enc_name][ctrl_group][k][split] for k in common]
                    per_obs_diffs = [_auprc(y, Pq[i]) - _auprc(y, Pc[i])
                                     for i in range(len(common))]
                    mean_q = float(np.mean([_auprc(y, p) for p in Pq]))
                    mean_c = float(np.mean([_auprc(y, p) for p in Pc]))
                    d_obs, lo_ci, hi_ci = _paired_bootstrap_gap(y, Pq, Pc)
                    _, perm_p = _paired_row_permutation(y, Pq, Pc)
                    dz = _cohens_dz(per_obs_diffs)
                    rows.append({
                        "encoder": enc_name, "quantum_head": q_model,
                        "split": split, "n_obs": len(common),
                        "mean_q": mean_q, "mean_c": mean_c,
                        "delta_auprc": d_obs, "boot_ci_lo": lo_ci, "boot_ci_hi": hi_ci,
                        "perm_p_two_sided": perm_p, "cohens_dz": dz,
                        "git_sha": sha,
                        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    })
                    if split == "pm":
                        key = f"{enc_name}/{q_model}"
                        p_full.append((key, perm_p))
                        if q_model == STRICT_MATCHED_QUANTUM:
                            p_strict.append((key, perm_p))

        # Bonferroni + Holm corrections.
        m_strict = max(len(p_strict), 1)
        m_full = max(len(p_full), 1)
        bonf_alpha_strict = alpha / m_strict
        bonf_alpha_full = alpha / m_full

        if p_strict:
            ks, pv_s = zip(*p_strict)
            rank_s, pass_s = _holm_step_down(list(pv_s), alpha)
            holm_strict = {ks[i]: (rank_s[i], pass_s[i]) for i in range(len(ks))}
        else:
            holm_strict = {}

        if p_full:
            kf, pv_f = zip(*p_full)
            rank_f, pass_f = _holm_step_down(list(pv_f), alpha)
            holm_full = {kf[i]: (rank_f[i], pass_f[i]) for i in range(len(kf))}
        else:
            holm_full = {}

        with MATCHED_CSV.open("w", newline="", encoding="utf-8") as mfh:
            mw = csv.DictWriter(mfh, fieldnames=MATCHED_COLS)
            mw.writeheader()
            for r in rows:
                key = f"{r['encoder']}/{r['quantum_head']}"
                is_strict = (r["quantum_head"] == STRICT_MATCHED_QUANTUM
                             and r["split"] == "pm")
                is_full_pm = r["split"] == "pm"

                if is_strict:
                    r["bonf_alpha_strict"] = bonf_alpha_strict
                    r["bonf_pass_strict"] = (
                        r["perm_p_two_sided"] <= bonf_alpha_strict
                        and r["delta_auprc"] > 0
                    )
                    rk, ps = holm_strict.get(key, ("", ""))
                    r["holm_rank_strict"] = rk
                    r["holm_pass_strict"] = bool(ps) and r["delta_auprc"] > 0
                else:
                    r["bonf_alpha_strict"] = r["bonf_pass_strict"] = ""
                    r["holm_rank_strict"] = r["holm_pass_strict"] = ""

                if is_full_pm:
                    r["bonf_alpha_full"] = bonf_alpha_full
                    r["bonf_pass_full"] = (
                        r["perm_p_two_sided"] <= bonf_alpha_full
                        and r["delta_auprc"] > 0
                    )
                    rk, pf = holm_full.get(key, ("", ""))
                    r["holm_rank_full"] = rk
                    r["holm_pass_full"] = bool(pf) and r["delta_auprc"] > 0
                else:
                    r["bonf_alpha_full"] = r["bonf_pass_full"] = ""
                    r["holm_rank_full"] = r["holm_pass_full"] = ""

                # Verdict (same triangulation rule as evaluate.py §5.1).
                if r["split"] == "pm":
                    ci_pos = r["boot_ci_lo"] > 0 and r["delta_auprc"] > 0
                    ci_neg = r["boot_ci_hi"] < 0 and r["delta_auprc"] < 0
                    holm_use = r["holm_pass_strict"] if is_strict else r["holm_pass_full"]
                    dz_med = abs(r["cohens_dz"]) >= 0.5 if not np.isnan(r["cohens_dz"]) else False
                    if ci_pos and bool(holm_use) and dz_med:
                        r["verdict"] = "quantum sig. better (triangulated)"
                    elif ci_neg and dz_med:
                        r["verdict"] = "classical sig. better"
                    elif ci_pos and dz_med:
                        r["verdict"] = "quantum better (CI+dz; fails multi-cell correction)"
                    else:
                        r["verdict"] = "tied"
                else:
                    r["verdict"] = ""

                mw.writerow({k: r.get(k, "") for k in MATCHED_COLS})

        # ---- print summary ---------------------------------------------------
        print("\n====== STRATIFIED K-FOLD MATCHED-CONTROL (PM) ======")
        print(f"  n_folds={cli.folds}  n_seeds={cli.seeds}  "
              f"obs_per_cell={cli.folds * cli.seeds}")
        print(f"  Bonferroni alpha (strict, {m_strict} cells) = {bonf_alpha_strict:.5f}")
        print(f"  Bonferroni alpha (full,   {m_full} cells)   = {bonf_alpha_full:.5f}")
        print()
        for r in rows:
            if r["split"] != "pm":
                continue
            tag = "STRICT" if r["quantum_head"] == STRICT_MATCHED_QUANTUM else "  full"
            print(
                f"  {tag}  {r['encoder']:25s} {r['quantum_head']:20s} "
                f"d={r['delta_auprc']:+.4f}  "
                f"CI[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}]  "
                f"perm_p={r['perm_p_two_sided']:.4f}  "
                f"d_z={r['cohens_dz']:+.2f}  "
                f"n_obs={r['n_obs']}  "
                f"verdict='{r['verdict']}'"
            )

    total_min = (time.time() - t_global) / 60
    print(f"\n[kfold] wall-clock: {total_min:.1f} min")
    print(f"[kfold] CV_CSV      -> {CV_CSV}")
    print(f"[kfold] SUMMARY     -> {SUMMARY_CSV}")
    print(f"[kfold] MATCHED     -> {MATCHED_CSV}")


if __name__ == "__main__":
    main()
