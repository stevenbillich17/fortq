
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

from src.embed import EmbeddingDataset
from src.eval_noisy import _load_checkpoint
from src.metrics import compute_metrics

from experiment_multiple_models.onnx_encoders import ENCODERS
from experiment_multiple_models.train import (
    CKPT_DIR, CKPT_TAG, MODEL_SPECS, _ckpt_name,
)

ROOT = Path("experiment_multiple_models")
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
EVAL_CSV = RESULTS_DIR / "multiple_models_eval.csv"
MATCHED_CSV = RESULTS_DIR / "matched_control_stats.csv"
PROBS_NPZ = CACHE_DIR / "all_probs.npz"

BOOT = 2000
PERM = 2000
RNG = np.random.default_rng(20260523)

# Q3 is the *strict* matched-control comparator (byte-identical interface to C1).
STRICT_MATCHED_QUANTUM = "vqc-claqs"
CLASSICAL_CONTROL = "vqc-claqs-classical"
QUANTUM_HEADS = ["qnn", "vqc-amp", "vqc-claqs", "vqc", "qlstm-amp"]

EVAL_COLS = ["encoder", "group", "model", "seed", "split", "test_set", "n", "pos_rate",
             "auprc", "auprc_ci_lo", "auprc_ci_hi",
             "f1", "precision", "recall", "ece", "brier",
             "threshold_used", "threshold_source", "ckpt", "git_sha", "timestamp"]

MATCHED_COLS = ["encoder", "quantum_head", "split", "n_seeds",
                "mean_q", "mean_c", "delta_auprc",
                "boot_ci_lo", "boot_ci_hi", "perm_p_two_sided", "cohens_dz",
                "bonf_alpha_strict", "bonf_pass_strict",
                "bonf_alpha_full",   "bonf_pass_full",
                "holm_rank_strict",  "holm_pass_strict",
                "holm_rank_full",    "holm_pass_full",
                "verdict", "git_sha", "timestamp"]


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def _probs(model, embeds: torch.Tensor, batch: int = 64) -> np.ndarray:
    out: list[float] = []
    for s in range(0, embeds.shape[0], batch):
        lg = model(embeds[s:s + batch])
        out.extend(torch.softmax(lg, dim=-1)[:, 1].cpu().tolist())
    return np.asarray(out)


def _auprc(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p))


def _auprc_ci(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    n = len(y); vals = []
    for _ in range(BOOT):
        b = RNG.integers(0, n, n)
        if y[b].sum() == 0:
            continue
        vals.append(_auprc(y[b], p[b]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _paired_bootstrap_gap(y: np.ndarray, Pq: list[np.ndarray], Pc: list[np.ndarray]):
    """Paired test-set bootstrap on the seed-mean AUPRC gap (Q - C)."""
    n = len(y); diffs = []
    for _ in range(BOOT):
        b = RNG.integers(0, n, n)
        if y[b].sum() == 0:
            continue
        mq = np.mean([_auprc(y[b], p[b]) for p in Pq])
        mc = np.mean([_auprc(y[b], p[b]) for p in Pc])
        diffs.append(mq - mc)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def _paired_row_permutation(y: np.ndarray, Pq: list[np.ndarray], Pc: list[np.ndarray]):
    """Paired row-permutation test on the seed-mean AUPRC gap (Q - C).

    For each row, with prob 0.5 swap (Q, C) predictions. Under H0
    (Q indistinguishable from C on these rows) this leaves the joint
    distribution unchanged, so the null gap distribution is the
    histogram of permuted gaps. Two-sided p-value: fraction of permuted
    |gap| >= observed |gap|.
    """
    n = len(y); n_seeds = len(Pq)
    mq0 = np.mean([_auprc(y, p) for p in Pq])
    mc0 = np.mean([_auprc(y, p) for p in Pc])
    observed = mq0 - mc0
    abs_obs = abs(observed)
    null_abs = []
    Pq_arr = np.stack(Pq, axis=0)  # [n_seeds, n]
    Pc_arr = np.stack(Pc, axis=0)
    for _ in range(PERM):
        swap = RNG.integers(0, 2, n).astype(bool)
        Pq_p = np.where(swap[None, :], Pc_arr, Pq_arr)
        Pc_p = np.where(swap[None, :], Pq_arr, Pc_arr)
        mq = np.mean([_auprc(y, Pq_p[s]) for s in range(n_seeds)])
        mc = np.mean([_auprc(y, Pc_p[s]) for s in range(n_seeds)])
        null_abs.append(abs(mq - mc))
    p = (np.sum(np.array(null_abs) >= abs_obs) + 1) / (PERM + 1)
    return float(observed), float(p)


def _cohens_dz(diffs_per_seed: list[float]) -> float:
    """Paired Cohen's d_z = mean(diff) / std(diff, ddof=1)."""
    d = np.asarray(diffs_per_seed, dtype=float)
    if d.size < 2:
        return float("nan")
    sd = float(d.std(ddof=1))
    if sd == 0:
        return float("inf") if d.mean() != 0 else 0.0
    return float(d.mean() / sd)


def _holm_step_down(p_values: list[float], alpha: float = 0.05) -> tuple[list[int], list[bool]]:
    """Holm-Bonferroni step-down. Returns (rank, pass_flag) per index."""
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


def _find_cache(encoder: str, prefix: str) -> Path:
    matches = sorted(glob.glob(str(CACHE_DIR / encoder / f"{prefix}_*.pt")))
    if not matches:
        raise FileNotFoundError(f"no cache for {encoder}/{prefix}")
    return Path(matches[-1])


def main() -> None:
    device = torch.device("cpu")
    sha = _git_sha()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[mm/eval] starting; encoders =", list(ENCODERS))

    eval_fh = EVAL_CSV.open("w", newline="", encoding="utf-8")
    eval_w = csv.DictWriter(eval_fh, fieldnames=EVAL_COLS); eval_w.writeheader()

    # probs[encoder][group][seed][split] = np.ndarray
    # labels[encoder][split] = np.ndarray
    all_probs: dict[str, dict[str, dict[int, dict[str, np.ndarray]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(dict))
    )
    all_labels: dict[str, dict[str, np.ndarray]] = defaultdict(dict)

    for enc_name in ENCODERS:
        try:
            val_cache = _find_cache(enc_name, "val")
            pm_cache = _find_cache(enc_name, "test_pm")
            nat_cache = _find_cache(enc_name, "test_nat")
        except FileNotFoundError as e:
            print(f"[mm/eval] !! skip encoder={enc_name}: {e}")
            continue
        sets: dict[str, tuple[torch.Tensor, np.ndarray, int, float]] = {}
        for tag, path in [("val", val_cache), ("pm", pm_cache), ("nat", nat_cache)]:
            ds = EmbeddingDataset(path)
            y = np.asarray(ds.get_labels())
            sets[tag] = (ds.embeddings.to(device), y, len(y), float(y.mean()))
            all_labels[enc_name][tag] = y
            print(f"[mm/eval] {enc_name}/{tag}: N={len(y)} pos_rate={y.mean():.4f}")

        for model_type, group in MODEL_SPECS:
            pattern = str(CKPT_DIR / f"emb_{model_type}_{CKPT_TAG}_{enc_name}_s*.pt")
            ckpts = sorted(glob.glob(pattern))
            if not ckpts:
                print(f"[mm/eval] !! no checkpoints for ({enc_name}, {model_type})")
                continue
            for cp in ckpts:
                cp = Path(cp)
                # The shared train_one loader needs args.bert_dim back. We override
                # cfg's bert_dim if present in the saved args (mm checkpoints carry it).
                model, ckpt = _load_checkpoint(cp, device)
                seed = int(ckpt.get("seed", -1))
                thr = ckpt.get("val_threshold")
                tsrc = "ckpt.val_threshold" if thr is not None else "fallback_0.5"
                thr = 0.5 if thr is None else float(thr)

                # split=val (from saved checkpoint)
                eval_w.writerow({**{c: "" for c in EVAL_COLS},
                    "encoder": enc_name, "group": group, "model": model_type, "seed": seed,
                    "split": "val", "test_set": "",
                    "auprc": round(float(ckpt.get("best_auprc", float("nan"))), 6),
                    "f1": ckpt.get("val_f1", ""),
                    "precision": ckpt.get("val_precision", ""),
                    "recall": ckpt.get("val_recall", ""),
                    "ece": ckpt.get("val_ece", ""),
                    "brier": ckpt.get("val_brier", ""),
                    "threshold_used": round(thr, 6), "threshold_source": tsrc,
                    "ckpt": cp.name, "git_sha": sha,
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds")})

                for tag in ("pm", "nat"):
                    emb, y, n, pr = sets[tag]
                    p = _probs(model, emb)
                    m = compute_metrics(y.tolist(), p.tolist(), threshold=thr, beta=0.5)
                    lo, hi = _auprc_ci(y, p)
                    all_probs[enc_name][group][seed][tag] = p
                    eval_w.writerow({
                        "encoder": enc_name, "group": group, "model": model_type, "seed": seed,
                        "split": "test", "test_set": tag, "n": n, "pos_rate": round(pr, 4),
                        "auprc": round(m.auprc, 6),
                        "auprc_ci_lo": round(lo, 6), "auprc_ci_hi": round(hi, 6),
                        "f1": round(m.f1, 6),
                        "precision": round(m.precision, 6), "recall": round(m.recall, 6),
                        "ece": round(m.ece, 6), "brier": round(m.brier, 6),
                        "threshold_used": round(thr, 6), "threshold_source": tsrc,
                        "ckpt": cp.name, "git_sha": sha,
                        "timestamp": dt.datetime.now().isoformat(timespec="seconds")})
                del model
    eval_fh.close()

    # ---- save probs npz for reproducible re-bootstrapping later ----
    save_kwargs: dict[str, np.ndarray] = {}
    for enc_name, by_group in all_probs.items():
        for group, by_seed in by_group.items():
            for seed, by_split in by_seed.items():
                for split, p in by_split.items():
                    save_kwargs[f"{enc_name}__{group}__s{seed}__{split}"] = p
        for split, y in all_labels[enc_name].items():
            save_kwargs[f"{enc_name}__y__{split}"] = y
    np.savez(PROBS_NPZ, **save_kwargs)
    print(f"[mm/eval] probs saved to {PROBS_NPZ}")

    # ---- per (encoder, quantum-head) matched-control triangulation ----
    # group label for vqc-claqs-classical
    ctrl_group = next(g for m, g in MODEL_SPECS if m == CLASSICAL_CONTROL)
    rows: list[dict] = []
    p_strict: list[tuple[str, float]] = []   # (key, p) for Q3 vs C1 per encoder
    p_full: list[tuple[str, float]] = []     # (key, p) for all Q*-vs-C1 cells

    for enc_name in all_probs:
        if ctrl_group not in all_probs[enc_name]:
            continue
        for q_model in QUANTUM_HEADS:
            q_group = next((g for m, g in MODEL_SPECS if m == q_model), None)
            if q_group is None or q_group not in all_probs[enc_name]:
                continue
            for split in ("pm", "nat"):
                # Per-seed AUPRC pairs
                seeds_q = sorted(s for s in all_probs[enc_name][q_group]
                                 if split in all_probs[enc_name][q_group][s])
                seeds_c = sorted(s for s in all_probs[enc_name][ctrl_group]
                                 if split in all_probs[enc_name][ctrl_group][s])
                common = sorted(set(seeds_q) & set(seeds_c))
                if not common:
                    continue
                y = all_labels[enc_name][split]
                Pq = [all_probs[enc_name][q_group][s][split] for s in common]
                Pc = [all_probs[enc_name][ctrl_group][s][split] for s in common]
                per_seed_diffs = [_auprc(y, Pq[i]) - _auprc(y, Pc[i]) for i in range(len(common))]
                mean_q = float(np.mean([_auprc(y, p) for p in Pq]))
                mean_c = float(np.mean([_auprc(y, p) for p in Pc]))
                d_obs, lo_ci, hi_ci = _paired_bootstrap_gap(y, Pq, Pc)
                _, perm_p = _paired_row_permutation(y, Pq, Pc)
                dz = _cohens_dz(per_seed_diffs)
                rows.append({
                    "encoder": enc_name, "quantum_head": q_model, "split": split,
                    "n_seeds": len(common),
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

    # ---- Bonferroni + Holm corrections on the PM strict + full grids ----
    alpha = 0.05
    m_strict = max(len(p_strict), 1)
    m_full = max(len(p_full), 1)
    bonf_alpha_strict = alpha / m_strict
    bonf_alpha_full = alpha / m_full

    p_strict_map = {k: p for k, p in p_strict}
    p_full_map = {k: p for k, p in p_full}
    if p_strict:
        keys_s = [k for k, _ in p_strict]; pv_s = [p for _, p in p_strict]
        rank_s, pass_s = _holm_step_down(pv_s, alpha)
        holm_strict = {keys_s[i]: (rank_s[i], pass_s[i]) for i in range(len(keys_s))}
    else:
        holm_strict = {}
    if p_full:
        keys_f = [k for k, _ in p_full]; pv_f = [p for _, p in p_full]
        rank_f, pass_f = _holm_step_down(pv_f, alpha)
        holm_full = {keys_f[i]: (rank_f[i], pass_f[i]) for i in range(len(keys_f))}
    else:
        holm_full = {}

    # ---- write matched_control_stats.csv with corrections + verdicts ----
    matched_fh = MATCHED_CSV.open("w", newline="", encoding="utf-8")
    mw = csv.DictWriter(matched_fh, fieldnames=MATCHED_COLS); mw.writeheader()
    for r in rows:
        key = f"{r['encoder']}/{r['quantum_head']}"
        is_strict = (r["quantum_head"] == STRICT_MATCHED_QUANTUM and r["split"] == "pm")
        is_in_full = (r["split"] == "pm")
        if is_strict:
            r["bonf_alpha_strict"] = bonf_alpha_strict
            r["bonf_pass_strict"] = (r["perm_p_two_sided"] <= bonf_alpha_strict) and (r["delta_auprc"] > 0)
            r["holm_rank_strict"], r["holm_pass_strict"] = holm_strict.get(key, ("", ""))
            r["holm_pass_strict"] = bool(r["holm_pass_strict"]) and (r["delta_auprc"] > 0)
        else:
            r["bonf_alpha_strict"] = r["bonf_pass_strict"] = ""
            r["holm_rank_strict"] = r["holm_pass_strict"] = ""
        if is_in_full:
            r["bonf_alpha_full"] = bonf_alpha_full
            r["bonf_pass_full"] = (r["perm_p_two_sided"] <= bonf_alpha_full) and (r["delta_auprc"] > 0)
            r["holm_rank_full"], r["holm_pass_full"] = holm_full.get(key, ("", ""))
            r["holm_pass_full"] = bool(r["holm_pass_full"]) and (r["delta_auprc"] > 0)
        else:
            r["bonf_alpha_full"] = r["bonf_pass_full"] = ""
            r["holm_rank_full"] = r["holm_pass_full"] = ""

        # Triangulated verdict: positive iff bootstrap CI excludes 0 AND
        # permutation p passes Holm AND |d_z| >= 0.5.
        if r["split"] == "pm":
            ci_pos = r["boot_ci_lo"] > 0 and r["delta_auprc"] > 0
            ci_neg = r["boot_ci_hi"] < 0 and r["delta_auprc"] < 0
            holm_use = (r["holm_pass_strict"] if is_strict else r["holm_pass_full"])
            dz_med = abs(r["cohens_dz"]) >= 0.5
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
    matched_fh.close()

    # ---- summary ----
    print("\n========== MATCHED-CONTROL TRIANGULATION (PM) ==========")
    print(f"  Bonferroni alpha (strict grid: {m_strict} cells) = {bonf_alpha_strict:.4f}")
    print(f"  Bonferroni alpha (full grid:  {m_full} cells) = {bonf_alpha_full:.4f}")
    print()
    for r in rows:
        if r["split"] != "pm":
            continue
        tag = "  STRICT" if r["quantum_head"] == STRICT_MATCHED_QUANTUM else "   full"
        print(f"{tag}  {r['encoder']:20s} {r['quantum_head']:20s} "
              f"d={r['delta_auprc']:+.4f}  CI[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}]  "
              f"perm_p={r['perm_p_two_sided']:.4f}  d_z={r['cohens_dz']:+.2f}  "
              f"verdict='{r['verdict']}'")
    print(f"\n[mm/eval] EVAL_CSV    -> {EVAL_CSV}")
    print(f"[mm/eval] MATCHED_CSV -> {MATCHED_CSV}")


if __name__ == "__main__":
    main()
