from __future__ import annotations

import torch

CDTYPE = torch.complex64


# ---------------------------------------------------------------------------
# Cached constants (per n_qubits / device)
# ---------------------------------------------------------------------------

_PERM_CACHE: dict = {}
_Z_CACHE: dict = {}
_PAULI_CACHE: dict = {}


def _bit(i: int, wire: int, n: int) -> int:
    """Bit of basis index i on `wire` (wire 0 = MSB)."""
    return (i >> (n - 1 - wire)) & 1


def cnot_perm(n: int, pairs: tuple[tuple[int, int], ...], device) -> torch.Tensor:
    """Composed permutation for a sequence of CNOTs, as an index map such that
    new_state = old_state[..., perm]."""
    key = (n, pairs, str(device))
    if key in _PERM_CACHE:
        return _PERM_CACHE[key]
    dim = 2 ** n
    m = list(range(dim))  # m[i] = image of basis state i under the gate sequence
    for i in range(dim):
        j = i
        for c, t in pairs:
            if _bit(j, c, n):
                j ^= 1 << (n - 1 - t)
        m[i] = j
    perm = [0] * dim
    for i in range(dim):
        perm[m[i]] = i          # new[j] = old[M^{-1}(j)]
    out = torch.tensor(perm, dtype=torch.long, device=device)
    _PERM_CACHE[key] = out
    return out


def ring_cnot_pairs(n: int, r: int = 1) -> tuple[tuple[int, int], ...]:
    return tuple((q, (q + r) % n) for q in range(n))


def zsigns(n: int, device) -> torch.Tensor:
    """[2^n, n] matrix of PauliZ eigenvalues (+1/-1) per wire."""
    key = (n, str(device))
    if key in _Z_CACHE:
        return _Z_CACHE[key]
    dim = 2 ** n
    out = torch.empty(dim, n, device=device)
    for i in range(dim):
        for q in range(n):
            out[i, q] = -1.0 if _bit(i, q, n) else 1.0
    _Z_CACHE[key] = out
    return out


def pauli_fulls(n: int, device) -> torch.Tensor:
    """[n, 3, D, D] full-register X/Y/Z operators per qubit (for noise channels)."""
    key = (n, str(device))
    if key in _PAULI_CACHE:
        return _PAULI_CACHE[key]
    I = torch.eye(2, dtype=CDTYPE, device=device)
    X = torch.tensor([[0, 1], [1, 0]], dtype=CDTYPE, device=device)
    Y = torch.tensor([[0, -1j], [1j, 0]], dtype=CDTYPE, device=device)
    Z = torch.tensor([[1, 0], [0, -1]], dtype=CDTYPE, device=device)
    out = []
    for q in range(n):
        per_p = []
        for P in (X, Y, Z):
            M = torch.ones(1, 1, dtype=CDTYPE, device=device)
            for w in range(n):
                M = torch.kron(M, P if w == q else I)
            per_p.append(M)
        out.append(torch.stack(per_p))
    res = torch.stack(out)  # [n, 3, D, D]
    _PAULI_CACHE[key] = res
    return res


# ---------------------------------------------------------------------------
# Gate matrices (differentiable in their angles)
# ---------------------------------------------------------------------------

def ry_mat(theta: torch.Tensor) -> torch.Tensor:
    """RY for scalar or batched theta -> [..., 2, 2] complex."""
    c = torch.cos(theta / 2)
    s = torch.sin(theta / 2)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2).to(CDTYPE)


def rz_mat(theta: torch.Tensor) -> torch.Tensor:
    half = theta / 2
    e_m = torch.exp(-1j * half.to(CDTYPE))
    e_p = torch.exp(1j * half.to(CDTYPE))
    zero = torch.zeros_like(e_m)
    row0 = torch.stack([e_m, zero], dim=-1)
    row1 = torch.stack([zero, e_p], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def rot_mat(phi: torch.Tensor, theta: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """PennyLane Rot = RZ(omega) @ RY(theta) @ RZ(phi)."""
    return rz_mat(omega) @ ry_mat(theta) @ rz_mat(phi)


def kron_chain(mats: list[torch.Tensor]) -> torch.Tensor:
    """kron(mats[0], mats[1], ...) — wire 0 is the leftmost (MSB) factor."""
    out = mats[0]
    for m in mats[1:]:
        out = torch.kron(out, m)
    return out


# ---------------------------------------------------------------------------
# Statevector simulator
# ---------------------------------------------------------------------------

def amplitude_embed(x: torch.Tensor) -> torch.Tensor:
    """[B, 2^n] real -> L2-normalised complex statevector (PennyLane
    AmplitudeEmbedding(normalize=True) on pre-sanitised input)."""
    x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    norm = x.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
    return (x / norm).to(CDTYPE)


def apply_1q(state: torch.Tensor, mat: torch.Tensor, wire: int, n: int) -> torch.Tensor:
    """Apply a single-qubit gate. mat: [2,2] (shared) or [B,2,2] (per-sample)."""
    B = state.shape[0]
    left, right = 2 ** wire, 2 ** (n - wire - 1)
    s = state.reshape(B, left, 2, right)
    if mat.dim() == 2:
        s = torch.einsum("ij,bljr->blir", mat, s)
    else:
        s = torch.einsum("bij,bljr->blir", mat, s)
    return s.reshape(B, -1)


def expvals_z(state: torch.Tensor, n: int) -> torch.Tensor:
    """[B, n] PauliZ expectation values."""
    probs = state.real ** 2 + state.imag ** 2
    return probs @ zsigns(n, state.device)


class StateSim:
    """Noiseless batched statevector simulator for one register size."""

    def __init__(self, n_qubits: int):
        self.n = n_qubits
        self.dim = 2 ** n_qubits

    def apply_unitary(self, state: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        return state @ U.transpose(-2, -1)          # (U @ psi) batched

    def apply_perm(self, state: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
        return state.index_select(-1, perm)

    def layer_unitary_su2(self, w_layer: torch.Tensor) -> torch.Tensor:
        """EfficientSU2 rotations of one layer: per-qubit RZ(w[q,1]) @ RY(w[q,0])."""
        mats = [rz_mat(w_layer[q, 1]) @ ry_mat(w_layer[q, 0]) for q in range(self.n)]
        return kron_chain(mats)

    def layer_unitary_rot(self, w_layer: torch.Tensor) -> torch.Tensor:
        """StronglyEntanglingLayers rotations of one layer: per-qubit Rot."""
        mats = [rot_mat(w_layer[q, 0], w_layer[q, 1], w_layer[q, 2]) for q in range(self.n)]
        return kron_chain(mats)


# ---------------------------------------------------------------------------
# Density-matrix simulator (depolarizing noise)
# ---------------------------------------------------------------------------

class DensitySim:
    """Batched density-matrix simulator (default.mixed equivalent)."""

    def __init__(self, n_qubits: int):
        self.n = n_qubits
        self.dim = 2 ** n_qubits

    def from_state(self, state: torch.Tensor) -> torch.Tensor:
        return state.unsqueeze(-1) * state.conj().unsqueeze(-2)   # [B, D, D]

    def apply_unitary(self, rho: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        return U @ rho @ U.conj().transpose(-2, -1)

    def apply_perm(self, rho: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
        return rho.index_select(-2, perm).index_select(-1, perm)

    def depolarize_all(self, rho: torch.Tensor, p: float) -> torch.Tensor:
        """Per-qubit DepolarizingChannel(p) on every qubit, in wire order —
        matches `_apply_noise` in src/vqc_noisy.py.

        Uses the identity X rho X + Y rho Y + Z rho Z = 2 Tr_q(rho) (x) I - rho,
        so the channel is rho -> (1 - 4p/3) rho + (2p/3) Tr_q(rho) (x) I_q —
        O(D^2) per qubit instead of six D x D matmuls.
        """
        if p <= 0:
            return rho
        B = rho.shape[0]
        for q in range(self.n):
            left, right = 2 ** q, 2 ** (self.n - q - 1)
            r6 = rho.reshape(B, left, 2, right, left, 2, right)
            tr_q = r6[:, :, 0, :, :, 0, :] + r6[:, :, 1, :, :, 1, :]  # [B,l,r,l,r]
            out = torch.zeros_like(r6)
            half_tr = 0.5 * tr_q
            out[:, :, 0, :, :, 0, :] = half_tr
            out[:, :, 1, :, :, 1, :] = half_tr
            rho = (1.0 - 4.0 * p / 3.0) * rho \
                + (4.0 * p / 3.0) * out.reshape(B, self.dim, self.dim)
        return rho

    def expvals_z(self, rho: torch.Tensor) -> torch.Tensor:
        diag = torch.diagonal(rho, dim1=-2, dim2=-1).real   # [B, D]
        return diag @ zsigns(self.n, rho.device)
