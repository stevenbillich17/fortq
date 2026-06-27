from __future__ import annotations

import csv
import datetime as dt
import glob
import subprocess
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from src.embed import EmbeddingDataset
from src.eval_noisy import _load_checkpoint
from src.metrics import compute_metrics

ROOT = Path("experiments_truncation/trunc_1")
CACHE_DIR = ROOT / "cache"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
CSV_PATH = RESULTS_DIR / "trunc_1_eval.csv"

BOOT = 2000
RNG = np.random.default_rng(20260523)

GROUPS = [
    ("vqc-claqs",            "vqc_noiseless"),
    ("vqc-claqs-classical",  "classical_control"),
]
CKPT_TAG = "trunc1"

COLS = ["group", "model", "seed", "split", "test_set", "n", "pos_rate",
        "auprc", "auprc_ci_lo", "auprc_ci_hi",
        "f1", "precision", "recall", "ece", "brier",
        "threshold_used", "threshold_source", "ckpt", "git_sha", "timestamp"]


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
    n = len(y)
    vals = []
    for _ in range(BOOT):
        b = RNG.integers(0, n, n)
        if y[b].sum() == 0:
            continue
        vals.append(_auprc(y[b], p[b]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _find_one(prefix: str) -> Path:
    matches = sorted(glob.glob(str(CACHE_DIR / f"{prefix}_*.pt")))
    assert matches, f"no cache for prefix={prefix}"
    return Path(matches[-1])


def main() -> None:
    device = torch.device("cpu")
    sha = _git_sha()
    val_cache = _find_one("val_inbudget")
    pm_cache = _find_one("test_pm_inbudget")
    nat_cache = _find_one("test_nat_inbudget")

    sets: dict[str, tuple[torch.Tensor, np.ndarray, int, float]] = {}
    for tag, path in [("val", val_cache), ("pm", pm_cache), ("nat", nat_cache)]:
        ds = EmbeddingDataset(path)
        y = np.asarray(ds.get_labels())
        sets[tag] = (ds.embeddings.to(device), y, len(y), float(y.mean()))
        print(f"[trunc_1/eval] {tag}: cache={path.name}  N={len(y)}  pos_rate={y.mean():.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fh = CSV_PATH.open("w", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=COLS)
    w.writeheader()

    # group -> [probs_seed0, probs_seed1, ...]  per split (for paired gap CI)
    test_probs: dict[str, dict[str, list[np.ndarray]]] = {"pm": {}, "nat": {}}
    test_auprc: dict[str, dict[str, list[float]]] = {"pm": {}, "nat": {}}

    for model_type, group in GROUPS:
        pattern = str(CKPT_DIR / f"emb_{model_type}_{CKPT_TAG}_s*.pt")
        ckpts = sorted(glob.glob(pattern))
        assert ckpts, f"no checkpoints for {model_type} -- run train.py first"
        for cp in ckpts:
            cp = Path(cp)
            model, ckpt = _load_checkpoint(cp, device)
            seed = int(ckpt.get("seed", -1))
            thr = ckpt.get("val_threshold")
            tsrc = "ckpt.val_threshold" if thr is not None else "fallback_0.5"
            thr = 0.5 if thr is None else float(thr)

            # split=val (reproduce reported numbers; no recompute)
            w.writerow({**{c: "" for c in COLS},
                "group": group, "model": model_type, "seed": seed,
                "split": "val", "test_set": "",
                "auprc": round(float(ckpt.get("best_auprc", float("nan"))), 6),
                "f1": ckpt.get("val_f1", ""),
                "precision": ckpt.get("val_precision", ""),
                "recall": ckpt.get("val_recall", ""),
                "ece": ckpt.get("val_ece", ""),
                "brier": ckpt.get("val_brier", ""),
                "threshold_used": round(thr, 6),
                "threshold_source": tsrc,
                "ckpt": cp.name, "git_sha": sha,
                "timestamp": dt.datetime.now().isoformat(timespec="seconds")})

            for tag in ("pm", "nat"):
                emb, y, n, pr = sets[tag]
                p = _probs(model, emb)
                m = compute_metrics(y.tolist(), p.tolist(), threshold=thr, beta=0.5)
                lo, hi = _auprc_ci(y, p)
                test_probs[tag].setdefault(group, []).append(p)
                test_auprc[tag].setdefault(group, []).append(m.auprc)
                w.writerow({
                    "group": group, "model": model_type, "seed": seed,
                    "split": "test", "test_set": tag, "n": n, "pos_rate": round(pr, 4),
                    "auprc": round(m.auprc, 6),
                    "auprc_ci_lo": round(lo, 6), "auprc_ci_hi": round(hi, 6),
                    "f1": round(m.f1, 6),
                    "precision": round(m.precision, 6), "recall": round(m.recall, 6),
                    "ece": round(m.ece, 6), "brier": round(m.brier, 6),
                    "threshold_used": round(thr, 6), "threshold_source": tsrc,
                    "ckpt": cp.name, "git_sha": sha,
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds")})
                print(f"  {group:<18} s{seed} {tag}: AUPRC={m.auprc:.4f} "
                      f"[{lo:.4f},{hi:.4f}] F1={m.f1:.4f}")
            del model
    fh.close()

    # ---- paired bootstrap on (vqc - classical_control) gaps per split ------
    def _gap_ci(tag: str):
        _, y, _, _ = sets[tag]
        Pv = test_probs[tag]["vqc_noiseless"]
        Pc = test_probs[tag]["classical_control"]
        n = len(y)
        diffs = []
        for _ in range(BOOT):
            b = RNG.integers(0, n, n)
            if y[b].sum() == 0:
                continue
            mv = np.mean([_auprc(y[b], pr[b]) for pr in Pv])
            mc = np.mean([_auprc(y[b], pr[b]) for pr in Pc])
            diffs.append(mv - mc)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return float(np.mean(diffs)), float(lo), float(hi)

    # Persist probabilities + labels for downstream re-bootstrap.
    np.savez(CACHE_DIR / "trunc_1_probs.npz",
             y_pm=sets["pm"][1], y_nat=sets["nat"][1],
             **{f"pm__{g}__s{i}": pr for g, lst in test_probs["pm"].items()
                for i, pr in enumerate(lst)},
             **{f"nat__{g}__s{i}": pr for g, lst in test_probs["nat"].items()
                for i, pr in enumerate(lst)})

    mean_v_pm = float(np.mean(test_auprc["pm"]["vqc_noiseless"]))
    mean_c_pm = float(np.mean(test_auprc["pm"]["classical_control"]))
    d_pm, lo_pm, hi_pm = _gap_ci("pm")
    mean_v_nat = float(np.mean(test_auprc["nat"]["vqc_noiseless"]))
    mean_c_nat = float(np.mean(test_auprc["nat"]["classical_control"]))
    d_nat, lo_nat, hi_nat = _gap_ci("nat")

    print("\n=========== trunc_1 HELD-OUT GAP (paired bootstrap 95% CI) ===========")
    print(f"  PM  : vqc={mean_v_pm:.4f}  classical_ctrl={mean_c_pm:.4f}  "
          f"Delta={d_pm:+.4f}  95% CI [{lo_pm:+.4f}, {hi_pm:+.4f}]")
    print(f"  NAT : vqc={mean_v_nat:.4f}  classical_ctrl={mean_c_nat:.4f}  "
          f"Delta={d_nat:+.4f}  95% CI [{lo_nat:+.4f}, {hi_nat:+.4f}]")

    def _verdict(d, lo, hi):
        if lo > 0:
            return "quantum sig. better"
        if hi < 0:
            return "classical sig. better"
        return "tied (CI straddles 0)"

    print(f"\n  PM  verdict : {_verdict(d_pm, lo_pm, hi_pm)}")
    print(f"  NAT verdict : {_verdict(d_nat, lo_nat, hi_nat)}")
    print(f"\n[trunc_1] CSV  -> {CSV_PATH}")
    print(f"[trunc_1] PROBS -> {CACHE_DIR / 'trunc_1_probs.npz'}")


if __name__ == "__main__":
    main()
