from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

FOLD_SEED = 20260601          # = stratify_kfold_evaluate.FOLD_SEED
INNER_SEED = 20260612         # nested-CV inner split seed (new)


def find_cache(cache_dir: Path, encoder: str, prefix: str) -> Path:
    matches = sorted(glob.glob(str(cache_dir / encoder / f"{prefix}_*.pt")))
    if not matches:
        raise FileNotFoundError(f"no cache {cache_dir}/{encoder}/{prefix}_*.pt")
    return Path(matches[0])


def load_cache(path: Path, device) -> tuple[torch.Tensor, torch.Tensor]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    emb = d["embeddings"].to(device=device, dtype=torch.float32)
    y = d["labels"].to(device=device, dtype=torch.long)
    return emb, y


def make_or_load_folds(
    labels: np.ndarray,
    splits_dir: Path,
    name: str,
    n_folds: int = 5,
    seed: int = FOLD_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds, persisted to data_splits/{name}.json with fingerprint."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    f = splits_dir / f"{name}_k{n_folds}_seed{seed}.json"
    if f.exists():
        blob = json.loads(f.read_text())
        return [(np.array(a), np.array(b)) for a, b in blob["folds"]]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = [(tr.tolist(), va.tolist())
             for tr, va in skf.split(np.zeros(len(labels)), labels)]
    payload = json.dumps({"n": len(labels), "n_folds": n_folds, "seed": seed,
                          "pos_rate": float(labels.mean()), "folds": folds})
    digest = hashlib.sha256(payload.encode()).hexdigest()
    f.write_text(json.dumps({"sha256": digest, "n": len(labels),
                             "n_folds": n_folds, "seed": seed,
                             "pos_rate": float(labels.mean()),
                             "folds": folds}, indent=0))
    return [(np.array(a), np.array(b)) for a, b in folds]


def inner_split(
    train_idx: np.ndarray, labels: np.ndarray, frac_val: float = 0.2,
    seed: int = INNER_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified inner split of a fold's training rows (nested-CV selection).

    The inner-val part is used only for epoch selection + threshold fitting;
    the outer fold-val rows stay untouched until final scoring.
    """
    rng = np.random.default_rng(seed)
    y = labels[train_idx]
    inner_va: list[int] = []
    for cls in (0, 1):
        cls_idx = train_idx[y == cls]
        k = max(1, int(round(frac_val * len(cls_idx))))
        inner_va.extend(rng.choice(cls_idx, size=k, replace=False).tolist())
    inner_va_set = set(inner_va)
    inner_tr = np.array([i for i in train_idx if i not in inner_va_set])
    return inner_tr, np.array(sorted(inner_va))
