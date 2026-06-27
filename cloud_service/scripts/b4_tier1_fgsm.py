from __future__ import annotations

import csv
import datetime as dt
import glob
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.embed import EmbeddingDataset
from src.metrics import compute_metrics
from scripts.a1_evaluate import _build_model, CKPT_SPEC, _git_sha, _auprc

OUT_CSV  = Path("adversial_attack/csv/b4_tier1_fgsm.csv")
OUT_NPZ  = Path("adversial_attack/cache/b4_tier1_pm_probs.npz")
PM_GLOB  = "noisy_results/A1/cache/test_a1_pm_*.pt"
EPS_GRID = [0.0, 0.005, 0.01, 0.02, 0.05]  # relative to ||x_i||_2; >0.1 saturates
BOOT     = 2000
RNG      = np.random.default_rng(20260517)  # same seed as A1 gap bootstrap
BATCH    = 64

# A1 PM clean AUPRC (seed-averaged) — eps=0 must reproduce these (sanity).
A1_PM_CLEAN = {"vqc_noiseless": 0.9275, "vqc_p0.3": 0.9365,
               "classical_control": 0.9376, "linear": 0.9220, "mlp": 0.9176}

COLS = ["group", "model", "seed", "train_noise_p", "eps_rel", "attack",
        "n", "pos_rate", "auprc", "acc_under_attack", "f1", "precision",
        "recall", "ece", "brier", "threshold_used", "ckpt", "git_sha", "timestamp"]


def _fgm_adv(model, emb: torch.Tensor, y: torch.Tensor, eps_rel: float) -> torch.Tensor:
    """One-step L2 FGM; per-example budget = eps_rel * ||x_i||_2."""
    if eps_rel == 0.0:
        return emb
    adv = []
    for s in range(0, emb.shape[0], BATCH):
        xb = emb[s:s + BATCH].clone().detach().requires_grad_(True)
        yb = y[s:s + BATCH]
        loss = F.cross_entropy(model(xb), yb)
        g = torch.autograd.grad(loss, xb)[0]
        gf = g.flatten(1)
        gn = gf.norm(dim=1, keepdim=True).clamp_min(1e-12)
        xn = xb.detach().flatten(1).norm(dim=1, keepdim=True)
        delta = (eps_rel * xn) * gf / gn
        adv.append((xb.detach().flatten(1) + delta).view_as(xb))
    return torch.cat(adv, 0)


@torch.no_grad()
def _probs(model, emb: torch.Tensor) -> np.ndarray:
    out = []
    for s in range(0, emb.shape[0], BATCH):
        out.extend(torch.softmax(model(emb[s:s + BATCH]), dim=-1)[:, 1].cpu().tolist())
    return np.asarray(out)


def main() -> None:
    device = torch.device("cpu")
    sha = _git_sha()
    f = sorted(glob.glob(PM_GLOB))
    assert f, "missing A1 PM cache — run scripts.a1_build_test_cache first"
    ds = EmbeddingDataset(f[-1])
    y_np = np.asarray(ds.get_labels())
    y_t = torch.as_tensor(y_np, dtype=torch.long, device=device)
    emb0 = ds.embeddings.to(device)
    n, pr = len(y_np), float(y_np.mean())
    print(f"[B4-T1] PM cache {Path(f[-1]).name}  N={n}  pos_rate={pr:.4f}")
    print(f"[B4-T1] FGM eps_rel grid = {EPS_GRID}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    fh = OUT_CSV.open("w", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader()

    # group -> eps -> [per-seed prob arrays]   (for the gap bootstrap)
    P: dict[str, dict[float, list[np.ndarray]]] = {}
    npz_store: dict[str, np.ndarray] = {"labels": y_np}

    for pattern, group in CKPT_SPEC:
        for cp in sorted(glob.glob(pattern)):
            cp = Path(cp)
            model, ckpt, tp = _build_model(cp, device)
            for p_ in model.parameters():
                p_.requires_grad_(False)
            model.eval()
            seed = int(ckpt.get("seed", -1))
            mt = ckpt["model_type"]
            thr = ckpt.get("val_threshold")
            thr = 0.5 if thr is None else float(thr)

            for eps in EPS_GRID:
                adv = _fgm_adv(model, emb0, y_t, eps)
                p = _probs(model, adv)
                m = compute_metrics(y_np.tolist(), p.tolist(), threshold=thr, beta=0.5)
                acc = float(((p >= thr).astype(int) == y_np).mean())
                P.setdefault(group, {}).setdefault(eps, []).append(p)
                npz_store[f"{group}__s{seed}__eps{eps}"] = p
                w.writerow({
                    "group": group, "model": mt, "seed": seed, "train_noise_p": tp,
                    "eps_rel": eps, "attack": "fgm_l2" if eps else "clean",
                    "n": n, "pos_rate": round(pr, 4), "auprc": round(m.auprc, 6),
                    "acc_under_attack": round(acc, 6), "f1": round(m.f1, 6),
                    "precision": round(m.precision, 6), "recall": round(m.recall, 6),
                    "ece": round(m.ece, 6), "brier": round(m.brier, 6),
                    "threshold_used": round(thr, 6), "ckpt": cp.name, "git_sha": sha,
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds")})
                print(f"  {group:<18} s{seed} eps={eps:<4} "
                      f"AUPRC={m.auprc:.4f} acc={acc:.4f}")
            del model
    fh.close()
    np.savez(OUT_NPZ, **npz_store)

    # ---- eps=0 sanity: must reproduce A1 PM clean AUPRC ----
    def gmean(g, e):
        v = [_auprc(y_np, pr) for pr in P.get(g, {}).get(e, [])]
        return float(np.mean(v)) if v else float("nan")

    print("\n--- eps=0 sanity (must match A1 PM clean) ---")
    for g, ref in A1_PM_CLEAN.items():
        got = gmean(g, 0.0)
        flag = "OK" if abs(got - ref) < 5e-3 else "  <-- MISMATCH"
        print(f"  {g:<18} got={got:.4f}  A1={ref:.4f}{flag}")

    # ---- decisive matched-control robustness gaps per eps ----
    print("\n================ B4 Tier-1 robustness gaps (PM) ================")
    print("  eps   vqc_nz   vqc_p.3  control   D_nz[CI]            D_p0.3[CI]")
    nb = len(y_np)
    summary = {}
    for eps in EPS_GRID:
        nz, p03, ctrl = (gmean("vqc_noiseless", eps), gmean("vqc_p0.3", eps),
                         gmean("classical_control", eps))
        Pc  = P["classical_control"][eps]
        Pnz = P["vqc_noiseless"][eps]
        Pp3 = P["vqc_p0.3"][eps]
        bnz, bp3 = [], []
        for _ in range(BOOT):
            b = RNG.integers(0, nb, nb)
            if y_np[b].sum() == 0:
                continue
            c = np.mean([_auprc(y_np[b], pr[b]) for pr in Pc])
            bnz.append(np.mean([_auprc(y_np[b], pr[b]) for pr in Pnz]) - c)
            bp3.append(np.mean([_auprc(y_np[b], pr[b]) for pr in Pp3]) - c)
        cnz = np.percentile(bnz, [2.5, 97.5])
        cp3 = np.percentile(bp3, [2.5, 97.5])
        summary[eps] = (nz - ctrl, cnz, p03 - ctrl, cp3)
        print(f"  {eps:<5} {nz:.4f}  {p03:.4f}  {ctrl:.4f}  "
              f"{nz-ctrl:+.4f}[{cnz[0]:+.4f},{cnz[1]:+.4f}]  "
              f"{p03-ctrl:+.4f}[{cp3[0]:+.4f},{cp3[1]:+.4f}]")

    print("\n  Pre-registered read (README §5):")
    h1 = any(d > 0 and ci[0] > 0 for e, (d, ci, _, _) in summary.items() if e > 0)
    h2 = any(d > 0 and ci[0] > 0 for e, (_, _, d, ci) in summary.items() if e > 0)
    print(f"  H1 (vqc_noiseless > control under attack, CI>0)  : "
          f"{'SUPPORTED' if h1 else 'not supported'}")
    print(f"  H2 (vqc_p0.3 degrades LESS, Du et al., CI>0)     : "
          f"{'SUPPORTED — investigate further' if h2 else 'not supported'}")
    if not (h1 or h2):
        print("  -> No matched-control robustness gap at any eps: directional "
              "negative. Tier-2 (text-space) only worthwhile if a trend exists.")
    print(f"\n[B4-T1] CSV -> {OUT_CSV}\n[B4-T1] probs -> {OUT_NPZ}")


if __name__ == "__main__":
    main()
