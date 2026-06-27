
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # cloud_service/

import pennylane as qml  # noqa: E402

from src.gpu_ready.heads import (  # noqa: E402
    EffSU2CircuitT, SELAmpCircuitT, AngleReuploadCircuitT,
)

N, DEPTH, BATCH = 8, 4, 6
torch.manual_seed(0)
np.random.seed(0)

failures: list[str] = []


def check(name: str, a: np.ndarray, b: np.ndarray, tol: float) -> None:
    d = float(np.max(np.abs(a - b)))
    status = "OK " if d < tol else "FAIL"
    print(f"  [{status}] {name:45s} max|delta| = {d:.2e}  (tol {tol:.0e})")
    if d >= tol:
        failures.append(name)


# ---------------------------------------------------------------------------
# 1. EfficientSU2 amplitude circuit (qnn / claqs ansatz), noiseless
# ---------------------------------------------------------------------------

def pl_effsu2(inputs: torch.Tensor, weights: torch.Tensor) -> np.ndarray:
    dev = qml.device("default.qubit", wires=N)

    @qml.qnode(dev, interface="torch")
    def circuit(x, w):
        qml.AmplitudeEmbedding(x, wires=range(N), normalize=True)
        for layer in range(DEPTH):
            for q in range(N):
                qml.RY(w[layer, q, 0], wires=q)
                qml.RZ(w[layer, q, 1], wires=q)
            for q in range(N):
                qml.CNOT(wires=[q, (q + 1) % N])
        return [qml.expval(qml.PauliZ(i)) for i in range(N)]

    out = [torch.stack(circuit(inputs[b], weights)) for b in range(inputs.shape[0])]
    return torch.stack(out).detach().numpy()


x = torch.randn(BATCH, 2 ** N)
blk = EffSU2CircuitT(N, DEPTH)
w = blk.qlayer.weights.detach().clone()
ours = blk(x).detach().numpy()
ref = pl_effsu2(x.double(), w.double())
check("EffSU2 amplitude (qnn/claqs) forward", ours, ref, 1e-4)

# gradient parity
xg = x.clone()
blk.zero_grad()
blk(xg).sum().backward()
g_ours = blk.qlayer.weights.grad.detach().numpy()

wt = w.double().requires_grad_(True)
dev = qml.device("default.qubit", wires=N)


@qml.qnode(dev, interface="torch")
def _c(xi, wi):
    qml.AmplitudeEmbedding(xi, wires=range(N), normalize=True)
    for layer in range(DEPTH):
        for q in range(N):
            qml.RY(wi[layer, q, 0], wires=q)
            qml.RZ(wi[layer, q, 1], wires=q)
        for q in range(N):
            qml.CNOT(wires=[q, (q + 1) % N])
    return [qml.expval(qml.PauliZ(i)) for i in range(N)]


loss = sum(torch.stack(_c(x[b].double(), wt)).sum() for b in range(BATCH))
loss.backward()
check("EffSU2 gradient d<Z>/dw", g_ours, wt.grad.detach().numpy(), 1e-3)

# ---------------------------------------------------------------------------
# 2. StronglyEntanglingLayers amplitude circuit (vqc-amp): ranges formula
# ---------------------------------------------------------------------------

def pl_sel_amp(inputs: torch.Tensor, weights: torch.Tensor) -> np.ndarray:
    dev = qml.device("default.qubit", wires=N)

    @qml.qnode(dev, interface="torch")
    def circuit(xi, wi):
        qml.AmplitudeEmbedding(xi, wires=range(N), normalize=True)
        qml.templates.StronglyEntanglingLayers(wi, wires=range(N))
        return [qml.expval(qml.PauliZ(i)) for i in range(N)]

    out = [torch.stack(circuit(inputs[b], weights)) for b in range(inputs.shape[0])]
    return torch.stack(out).detach().numpy()


# depth > n-1 so the ranges formula wraps — the part most worth testing
DEPTH_SEL = 9
blk2 = SELAmpCircuitT(N, DEPTH_SEL)
w2 = blk2.qlayer.weights.detach().clone()
ours2 = blk2(x).detach().numpy()
ref2 = pl_sel_amp(x.double(), w2.double())
check(f"SEL amplitude (vqc-amp, depth={DEPTH_SEL}) forward", ours2, ref2, 1e-4)

# ---------------------------------------------------------------------------
# 3. Angle encoding + data re-uploading (vqc)
# ---------------------------------------------------------------------------

def pl_angle(inputs: torch.Tensor, weights: torch.Tensor) -> np.ndarray:
    dev = qml.device("default.qubit", wires=N)

    @qml.qnode(dev, interface="torch")
    def circuit(xi, wi):
        for layer in range(DEPTH):
            for i in range(N):
                qml.RY(xi[i], wires=i)
            qml.templates.StronglyEntanglingLayers(
                wi[layer: layer + 1], wires=range(N)
            )
        return [qml.expval(qml.PauliZ(i)) for i in range(N)]

    out = [torch.stack(circuit(inputs[b], weights)) for b in range(inputs.shape[0])]
    return torch.stack(out).detach().numpy()


angles = torch.tanh(torch.randn(BATCH, N))
blk3 = AngleReuploadCircuitT(N, DEPTH)
w3 = blk3.qlayer.weights.detach().clone()
ours3 = blk3(angles).detach().numpy()
ref3 = pl_angle(angles.double(), w3.double())
check("Angle re-uploading (vqc) forward", ours3, ref3, 1e-4)

# ---------------------------------------------------------------------------
# 4. Depolarizing noise: EffSU2 on default.mixed
# ---------------------------------------------------------------------------

P_NOISE = 0.1


def pl_effsu2_noisy(inputs: torch.Tensor, weights: torch.Tensor) -> np.ndarray:
    dev = qml.device("default.mixed", wires=N)

    @qml.qnode(dev, interface="torch")
    def circuit(xi, wi):
        qml.AmplitudeEmbedding(xi, wires=range(N), normalize=True)
        for layer in range(DEPTH):
            for q in range(N):
                qml.RY(wi[layer, q, 0], wires=q)
                qml.RZ(wi[layer, q, 1], wires=q)
            for q in range(N):
                qml.CNOT(wires=[q, (q + 1) % N])
            for q in range(N):
                qml.DepolarizingChannel(P_NOISE, wires=q)
        return [qml.expval(qml.PauliZ(i)) for i in range(N)]

    out = [torch.stack(circuit(inputs[b], weights)) for b in range(inputs.shape[0])]
    return torch.stack(out).detach().numpy()


blk4 = EffSU2CircuitT(N, DEPTH, noise_type="depolarizing", noise_p=P_NOISE)
with torch.no_grad():
    blk4.qlayer.weights.copy_(w)             # same weights as test 1
ours4 = blk4(x).detach().numpy()
ref4 = pl_effsu2_noisy(x.double(), w.double())
check(f"EffSU2 + depolarizing p={P_NOISE} (density matrix)", ours4, ref4, 1e-4)

# noiseless sanity: p=0 density path == statevector path
blk5 = EffSU2CircuitT(N, DEPTH, noise_type="depolarizing", noise_p=1e-12)
with torch.no_grad():
    blk5.qlayer.weights.copy_(w)
check("density(p~0) == statevector", blk5(x).detach().numpy(), ours, 1e-4)

# ---------------------------------------------------------------------------

print()
if failures:
    print(f"PARITY FAILED: {failures}")
    sys.exit(1)
print("ALL PARITY CHECKS PASSED")
