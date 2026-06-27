"""
gpu_ready — pure-PyTorch quantum circuit simulation, GPU-capable, noise-capable.

Replaces the PennyLane backends (`default.qubit` / `default.mixed`) used in
`src/vqc.py` / `src/vqc_noisy.py` with hand-rolled batched torch simulators:

  - statevector simulation for noiseless circuits  (complex64, [B, 2^n])
  - density-matrix simulation for depolarizing-noise circuits ([B, 2^n, 2^n])

At n_qubits = 8 the state is 256-dim, so whole-batch GPU simulation is
orders of magnitude faster than PennyLane's per-circuit dispatch, and the
noisy (density-matrix) path runs on GPU too — which `default.mixed` cannot.

Numerical parity with the PennyLane implementations is verified by
`cloud_service/experiments/experiment_robust/parity_test.py`.
"""
from .simulator import (
    amplitude_embed,
    expvals_z,
    StateSim,
    DensitySim,
)
from .heads import (
    EffSU2CircuitT,
    SELAmpCircuitT,
    AngleReuploadCircuitT,
    VQCBlockCLAQST,
    QNNBlockT,
    VQCBlockAmpT,
    VQCBlockT,
    CLAQSClassicalBlock,
)
from .classifier import EmbeddingClassifierT, SparseProjection, AngleClassicalBlock, SparseAngleClassifier
from .trainer import FocalLoss, train_one_gpu, TrainResult
