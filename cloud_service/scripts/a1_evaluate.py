from __future__ import annotations

import csv
import datetime as dt
import glob
import subprocess
from pathlib import Path

import numpy as np
import torch

from src.embed     import EmbeddingDataset
from src.metrics   import compute_metrics
from src.eval_noisy import _load_checkpoint
from src.vqc_noisy import VQCBlockCLAQSNoisy

A1   = Path("noisy_results/A1")
CSV  = A1 / "csv" / "a1_test_results.csv"
BOOT = 2000
RNG  = np.random.default_rng(20260517)

# (glob, group) — the decisive set (A1 README §3.2 minimum + classical floor)
CKPT_SPEC = [
    ("runs/emb_vqc-claqs_s*.pt",                                  "vqc_noiseless"),
    ("noisy_results/checkpoints/emb_vqc-claqs_p3e-1_s*.pt",       "vqc_p0.3"),
    ("noisy_results/checkpoints/emb_vqc-claqs-classical_deadvqc_s*.pt", "classical_control"),
    ("runs/emb_linear_s*.pt",                                     "linear"),
    ("runs/emb_mlp_s*.pt",                                        "mlp"),
]

COLS = ["group", "model", "seed", "train_noise_p", "split", "test_set",
        "n", "pos_rate", "auprc", "auprc_ci_lo", "auprc_ci_hi",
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
    out = []
    for s in range(0, embeds.shape[0], batch):
        lg = model(embeds[s:s + batch])
        out.extend(torch.softmax(lg, dim=-1)[:, 1].cpu().tolist())
    return np.asarray(out)


def _auprc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


def _auprc_ci(y: np.ndarray, p: np.ndarray):
    n = len(y)
    vals = []
    for _ in range(BOOT):
        b = RNG.integers(0, n, n)
        if y[b].sum() == 0:
            continue
        vals.append(_auprc(y[b], p[b]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _build_model(ckpt_path: Path, device):
    """Reconstruct model; for p>0 vqc-claqs evaluate UNDER training noise."""
    model, ckpt = _load_checkpoint(ckpt_path, device)
    cfg = ckpt["args"]
    tp = float(cfg.get("noise_p", 0.0) or 0.0)
    if ckpt["model_type"] == "vqc-claqs" and tp > 0:
        nt = cfg.get("noise_type", "depolarizing") or "depolarizing"
        nb = VQCBlockCLAQSNoisy(
            n_qubits=int(cfg.get("n_qubits", 8)),
            q_depth=int(cfg.get("q_depth", 3)),
            n_chunks=int(cfg.get("n_chunks", 4)),
            noise_type=nt, noise_p=tp,
        ).to(device)
        with torch.no_grad():
            nb.qlayer.weights.data.copy_(model.vqc.qlayer.weights.data)
        model.vqc = nb
        model.eval()
    return model, ckpt, tp


def main() -> None:
    device = torch.device("cpu")
    sha = _git_sha()
    sets = {}
    for tag in ("pm", "nat"):
        f = sorted(glob.glob(str(A1 / "cache" / f"test_a1_{tag}_*.pt")))
        assert f, f"missing A1 {tag} cache — run scripts.a1_build_test_cache"
        ds = EmbeddingDataset(f[-1])
        y = np.asarray(ds.get_labels())
        sets[tag] = (ds.embeddings.to(device), y, len(y), float(y.mean()))
        print(f"[A1] {tag}: N={len(y)} pos_rate={y.mean():.4f}")

    CSV.parent.mkdir(parents=True, exist_ok=True)
    fh = CSV.open("w", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader()

    # group -> {seed: auprc}  and  group -> [pm prob arrays]  (reused for the
    # gap bootstrap so the slow default.mixed pass is NOT repeated).
    pm_auprc: dict[str, dict[int, float]] = {}
    pm_probs: dict[str, list[np.ndarray]] = {}

    for pattern, group in CKPT_SPEC:
        for cp in sorted(glob.glob(pattern)):
            cp = Path(cp)
            model, ckpt, tp = _build_model(cp, device)
            seed = int(ckpt.get("seed", -1))
            mt = ckpt["model_type"]
            thr = ckpt.get("val_threshold")
            tsrc = "ckpt.val_threshold" if thr is not None else "fallback_0.5"
            thr = 0.5 if thr is None else float(thr)

            # split=val (reproduce the reported numbers, no recompute)
            w.writerow({**{c: "" for c in COLS},
                "group": group, "model": mt, "seed": seed, "train_noise_p": tp,
                "split": "val", "test_set": "", "n": "", "pos_rate": "",
                "auprc": round(float(ckpt.get("best_auprc", float("nan"))), 6),
                "f1": ckpt.get("val_f1", ""), "precision": ckpt.get("val_precision", ""),
                "recall": ckpt.get("val_recall", ""), "ece": ckpt.get("val_ece", ""),
                "brier": ckpt.get("val_brier", ""), "threshold_used": round(thr, 6),
                "threshold_source": tsrc, "ckpt": cp.name,
                "git_sha": sha, "timestamp": dt.datetime.now().isoformat(timespec="seconds")})

            for tag, (emb, y, n, pr) in sets.items():
                p = _probs(model, emb)
                m = compute_metrics(y.tolist(), p.tolist(), threshold=thr, beta=0.5)
                lo, hi = _auprc_ci(y, p)
                if tag == "pm":
                    pm_auprc.setdefault(group, {})[seed] = m.auprc
                    pm_probs.setdefault(group, []).append(p)
                w.writerow({
                    "group": group, "model": mt, "seed": seed, "train_noise_p": tp,
                    "split": "test", "test_set": tag, "n": n, "pos_rate": round(pr, 4),
                    "auprc": round(m.auprc, 6), "auprc_ci_lo": round(lo, 6),
                    "auprc_ci_hi": round(hi, 6), "f1": round(m.f1, 6),
                    "precision": round(m.precision, 6), "recall": round(m.recall, 6),
                    "ece": round(m.ece, 6), "brier": round(m.brier, 6),
                    "threshold_used": round(thr, 6), "threshold_source": tsrc,
                    "ckpt": cp.name, "git_sha": sha,
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds")})
                print(f"  {group:<18} s{seed} {tag}: AUPRC={m.auprc:.4f} "
                      f"[{lo:.4f},{hi:.4f}] F1={m.f1:.4f} ({tsrc})")
            del model
    fh.close()

    # ---- decisive gaps on PM (the selection-bias question) ----
    def gmean(g):
        v = list(pm_auprc.get(g, {}).values())
        return float(np.mean(v)) if v else float("nan")

    nz, p03, ctrl = gmean("vqc_noiseless"), gmean("vqc_p0.3"), gmean("classical_control")
    d_nz, d_p03 = nz - ctrl, p03 - ctrl

    # paired test-set bootstrap on PM for the two gaps (reuse cached probs)
    _, yp, _, _ = sets["pm"]
    P = {g: pm_probs[g] for g in ("vqc_noiseless", "vqc_p0.3", "classical_control")}
    # Persist PM probs + labels so the gap CI is reproducible with zero re-inference.
    np.savez(A1 / "cache" / "a1_pm_probs.npz", labels=yp,
             **{f"{g}__s{i}": pr for g, lst in pm_probs.items()
                for i, pr in enumerate(lst)})
    n = len(yp)
    bd_nz, bd_p03 = [], []
    for _ in range(BOOT):
        b = RNG.integers(0, n, n)
        if yp[b].sum() == 0:
            continue
        c = np.mean([_auprc(yp[b], pr[b]) for pr in P["classical_control"]])
        bd_nz.append(np.mean([_auprc(yp[b], pr[b]) for pr in P["vqc_noiseless"]]) - c)
        bd_p03.append(np.mean([_auprc(yp[b], pr[b]) for pr in P["vqc_p0.3"]]) - c)
    ci_nz = np.percentile(bd_nz, [2.5, 97.5])
    ci_p03 = np.percentile(bd_p03, [2.5, 97.5])

    print("\n================ A1 PRIMARY (PM, prevalence-matched) ================")
    print(f"  vqc_noiseless     AUPRC = {nz:.4f}")
    print(f"  vqc_p0.3          AUPRC = {p03:.4f}")
    print(f"  classical_control AUPRC = {ctrl:.4f}")
    print(f"  Delta noiseless (vqc_p0 - control) = {d_nz:+.4f}  "
          f"95% CI [{ci_nz[0]:+.4f}, {ci_nz[1]:+.4f}]")
    print(f"  Delta p=0.3     (vqc_p0.3 - control) = {d_p03:+.4f}  "
          f"95% CI [{ci_p03[0]:+.4f}, {ci_p03[1]:+.4f}]")
    print("\n  Pre-registered verdict (A1 README §5):")
    surv_nz = d_nz > 0 and ci_nz[0] > 0
    if surv_nz and d_p03 > 0:
        print("  -> PRIMARY CLAIM SURVIVES on held-out test "
              "(noiseless gap > 0 with CI excluding 0; p=0.3 gap > 0).")
    elif surv_nz:
        print("  -> RE-SCOPE: noiseless quantum advantage holds on test; "
              "p=0.3 robustness suggestive but not test-significant (→ A2).")
    else:
        print("  -> PRIMARY CLAIM FAILS on held-out test: the noiseless gap "
              "did not survive — it was (partly) a selection artifact. "
              "Report honestly; pivot to methodology + B9 + replication.")
    print(f"\n[A1] CSV -> {CSV}")


if __name__ == "__main__":
    main()
