"""
Descriptors of the *ansatz* only (no data, no training), computed on the
gpu_ready statevector simulator from |0>^n with parameters theta ~ U(0, 2pi)
(the actual _WeightHolder init distribution). For EfficientSU2 (the qnn /
vqc-claqs shared ansatz) and StronglyEntangling (vqc-amp), at depths
{1,2,4,8,16}:

  - Expressibility (Sim, Johnson & Aspuru-Guzik 2019): KL divergence of the
    sampled output-state fidelity distribution from the Haar distribution
    P_Haar(F) = (D-1)(1-F)^(D-2), D = 2^n.  Lower KL = more expressive.
  - Entangling capability: Meyer-Wallach Q = (2/n) sum_q (1 - Tr rho_q^2),
    averaged over random parameter sets.  Q in [0,1], 0 = product.
  - Entanglement contribution: Q for the same ansatz with all CNOTs removed
    (product circuit) vs intact (descriptor-level companion to the T5 ablation).

Run from cloud_service/:
  ..\\venv\\Scripts\\python.exe experiments\\experiment_expressibility\\run_expressibility.py
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CLOUD = HERE.parents[1]
sys.path.insert(0, str(CLOUD))

from src.gpu_ready.simulator import (  # noqa: E402
    CDTYPE, apply_1q, ry_mat, rz_mat, rot_mat, cnot_perm, ring_cnot_pairs,
)

RESULTS = HERE / "results"
DEPTHS = [1, 2, 4, 8, 16]
N_QUBITS = 8
M_SAMPLES = 5000
NBINS = 75
SEED = 20260615


def _w(B, depth, n, k, seed, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.rand(B, depth, n, k, generator=g) * 2 * math.pi).to(device)


def zero_state(B, n, device):
    s = torch.zeros(B, 2 ** n, dtype=CDTYPE, device=device)
    s[:, 0] = 1.0
    return s


def effsu2_states(B, n, depth, seed, device, entangle=True):
    """Amplitude-ansatz: [RY,RZ per qubit, ring CNOT(r=1)] x depth, from |0>."""
    w = _w(B, depth, n, 2, seed, device)
    state = zero_state(B, n, device)
    perm = cnot_perm(n, ring_cnot_pairs(n, 1), device)
    for l in range(depth):
        for q in range(n):
            state = apply_1q(state, ry_mat(w[:, l, q, 0]), q, n)
            state = apply_1q(state, rz_mat(w[:, l, q, 1]), q, n)
        if entangle:
            state = state.index_select(-1, perm)
    return state


def sel_states(B, n, depth, seed, device, entangle=True):
    """StronglyEntangling: [Rot per qubit, CNOT range (l%(n-1))+1] x depth."""
    w = _w(B, depth, n, 3, seed, device)
    state = zero_state(B, n, device)
    for l in range(depth):
        for q in range(n):
            state = apply_1q(
                state, rot_mat(w[:, l, q, 0], w[:, l, q, 1], w[:, l, q, 2]), q, n)
        if entangle:
            r = (l % (n - 1)) + 1 if n > 1 else 0
            perm = cnot_perm(n, ring_cnot_pairs(n, r), device)
            state = state.index_select(-1, perm)
    return state


ANSATZE = {"effsu2": effsu2_states, "sel": sel_states}


def expressibility_kl(state_fn, n, depth, M, device, seed):
    Sa = state_fn(M, n, depth, seed, device)
    Sb = state_fn(M, n, depth, seed + 7_000_003, device)
    F = (Sa.conj() * Sb).sum(-1).abs() ** 2
    F = F.real.clamp(0.0, 1.0).cpu().numpy()
    edges = np.linspace(0.0, 1.0, NBINS + 1)
    hist, _ = np.histogram(F, bins=edges)
    P = hist / hist.sum()
    D = 2 ** n
    lo, hi = edges[:-1], edges[1:]
    Phaar = (1.0 - lo) ** (D - 1) - (1.0 - hi) ** (D - 1)
    Phaar = Phaar / Phaar.sum()
    eps = 1e-12
    mask = P > 0
    kl = float(np.sum(P[mask] * np.log((P[mask] + eps) / (Phaar[mask] + eps))))
    return kl, float(F.mean())


def meyer_wallach(state_fn, n, depth, M, device, seed, entangle=True):
    S = state_fn(M, n, depth, seed, device, entangle=entangle)
    q_sum = torch.zeros(M, device=device)
    for q in range(n):
        left, right = 2 ** q, 2 ** (n - q - 1)
        psi = S.reshape(M, left, 2, right)
        rho = torch.einsum("blar,blcr->bac", psi, psi.conj())   # [M,2,2]
        purity = (rho.abs() ** 2).sum(dim=(-2, -1)).real         # [M]
        q_sum = q_sum + 2.0 * (1.0 - purity)
    return float((q_sum / n).mean().item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--samples", type=int, default=M_SAMPLES)
    cli = ap.parse_args()
    device = torch.device(cli.device)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "expressibility.csv"
    rows = []
    t0 = time.time()

    print(f"D = {2 ** N_QUBITS}, M = {cli.samples}, depths = {DEPTHS}\n")
    for name, fn in ANSATZE.items():
        for depth in DEPTHS:
            kl, fbar = expressibility_kl(fn, N_QUBITS, depth, cli.samples, device, SEED)
            mw = meyer_wallach(fn, N_QUBITS, depth, cli.samples, device, SEED, True)
            mw_prod = meyer_wallach(fn, N_QUBITS, depth, cli.samples, device, SEED, False)
            row = dict(ansatz=name, depth=depth, expr_kl=round(kl, 5),
                       mean_fidelity=round(fbar, 5), mw_entangled=round(mw, 5),
                       mw_product=round(mw_prod, 5), n_qubits=N_QUBITS,
                       n_samples=cli.samples)
            rows.append(row)
            print(f"  {name:7s} L={depth:2d} | expr_KL={kl:7.4f} | "
                  f"MW(ent)={mw:.4f} | MW(prod)={mw_prod:.4f}")

    import csv
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n  -> {out}  ({len(rows)} rows)")
    print(f"wall-clock: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
