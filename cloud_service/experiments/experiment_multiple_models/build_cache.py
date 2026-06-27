
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from src.data import (
    LABEL_CANDIDATES, TEXT_CANDIDATES, _find_column, _label_to_int, _normalize_turns,
)

from experiment_multiple_models.onnx_encoders import ENCODERS, ONNXEncoder

ROOT = Path("experiment_multiple_models")
CACHE_DIR = ROOT / "cache"
MAN_DIR = ROOT / "manifest"
TRUNC_MANIFEST = Path("experiments_truncation/trunc_1/manifest/indices.json")

DATASET = "lmsys/toxic-chat"
DATASET_CONFIG = "toxicchat0124"
MAX_TURNS = 1
MAX_TOKENS = 512
BATCH = 16


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _materialise_split(split, idx: list[int], tcol: str, lcol: str) -> tuple[list[str], list[int]]:
    """Pull the (text, label) pairs for the given row indices."""
    sl = split.select(idx)
    texts, labels = [], []
    for i in range(len(sl)):
        turns = _normalize_turns(sl[i][tcol])[:MAX_TURNS]
        if not turns:
            turns = [""]
        texts.append(turns[0])  # max_turns=1: project pipeline uses the first turn
        labels.append(_label_to_int(sl[i][lcol]))
    return texts, labels


def _build_one_encoder(name: str, splits: dict[str, dict]) -> None:
    """Embed every split with one encoder, write 4 .pt caches."""
    out_dir = CACHE_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[mm] === encoder: {name} === (writes to {out_dir})")
    enc = ONNXEncoder(name, max_tokens=MAX_TOKENS, device="cpu")

    for split_name, payload in splits.items():
        cache_path = out_dir / f"{split_name}_t{MAX_TURNS}_tok{MAX_TOKENS}_N{len(payload['texts'])}.pt"
        if cache_path.exists():
            print(f"[mm] SKIP {cache_path.name} (exists)")
            continue
        texts: list[str] = payload["texts"]
        labels: list[int] = payload["labels"]
        embs: list[torch.Tensor] = []
        for s in tqdm(range(0, len(texts), BATCH), desc=f"  {split_name}"):
            embs.append(enc.encode_batch(texts[s:s + BATCH]))
        E = torch.cat(embs, dim=0).unsqueeze(1)  # [N, 1, d_enc]
        L = torch.tensor(labels, dtype=torch.long)
        torch.save({"embeddings": E, "labels": L}, cache_path)
        print(f"[mm] saved {cache_path.name}  shape={tuple(E.shape)}  pos={int(L.sum())}/{L.numel()}")

    # Reclaim the model immediately so the next encoder loads cleanly.
    del enc


def main() -> None:
    ap = argparse.ArgumentParser(description="Build per-encoder caches (5 encoders × 4 splits).")
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS),
                    help="Encoders to build (default: all 5).")
    cli = ap.parse_args()

    assert TRUNC_MANIFEST.exists(), \
        f"trunc_1 manifest missing at {TRUNC_MANIFEST} — run that experiment first"
    manifest = json.loads(TRUNC_MANIFEST.read_text(encoding="utf-8"))
    print(f"[mm] loaded trunc_1 manifest: encoder={manifest['encoder']} "
          f"max_tokens(trunc_1)={manifest['max_tokens']} "
          f"sampling_seed={manifest['sampling_seed']}")

    ds = load_dataset(DATASET, DATASET_CONFIG)
    train_split, test_split = ds["train"], ds["test"]
    tcol = _find_column(train_split[0], TEXT_CANDIDATES)
    lcol = _find_column(train_split[0], LABEL_CANDIDATES)

    # Pull the four index lists from the manifest, materialise texts+labels once.
    splits: dict[str, dict] = {}
    for split_name, src_split in [("train", train_split), ("val", test_split),
                                  ("test_pm", test_split), ("test_nat", test_split)]:
        if split_name == "train":
            idx = manifest["train"]["indices"]
        elif split_name == "val":
            idx = manifest["val"]["indices"]
        elif split_name == "test_pm":
            idx = manifest["pm"]["indices"]
        else:  # test_nat
            idx = manifest["nat"]["indices"]
        texts, labels = _materialise_split(src_split, idx, tcol, lcol)
        splits[split_name] = {"texts": texts, "labels": labels, "indices": idx}
        print(f"[mm] split={split_name:8s}  N={len(texts):5d}  "
              f"pos_rate={sum(labels)/max(len(labels),1):.4f}")

    # Sanity: PM/NAT disjoint from val (replicates A1 / trunc_1 invariant).
    val_set = set(splits["val"]["indices"])
    assert not (val_set & set(splits["test_pm"]["indices"])), "PM overlaps val"
    assert not (val_set & set(splits["test_nat"]["indices"])), "NAT overlaps val"

    # Write our own manifest copy so this study is provenance-self-contained.
    MAN_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TRUNC_MANIFEST, MAN_DIR / "indices.json")
    fp_src = TRUNC_MANIFEST.with_name("fingerprint.txt")
    if fp_src.exists():
        shutil.copy2(fp_src, MAN_DIR / "trunc_1_fingerprint.txt")
    (MAN_DIR / "study_meta.txt").write_text(
        f"experiment_multiple_models  git_sha={_git_sha()}\n"
        f"indices loaded verbatim from {TRUNC_MANIFEST}\n"
        f"max_tokens(this study) = {MAX_TOKENS}  (trunc_1 also used {manifest['max_tokens']})\n"
        f"max_turns = {MAX_TURNS}\n"
        f"L2-normalise pooled outputs = TRUE (cross-encoder scale consistency)\n"
        f"encoders = {list(ENCODERS)}\n",
        encoding="utf-8",
    )

    for name in cli.encoders:
        _build_one_encoder(name, splits)

    print(f"\n[mm] all caches written under {CACHE_DIR}")


if __name__ == "__main__":
    main()
