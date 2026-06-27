from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

import torch
from datasets import load_dataset
import datasets as _datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel

from src.data import (
    ConversationDataset, _find_column, _label_to_int,
    TEXT_CANDIDATES, LABEL_CANDIDATES,
)

ENCODER, CFG = "distilbert-base-uncased", "toxicchat0124"
MAX_TURNS, MAX_TOKENS = 1, 128
SLICE_START = 256          # val = ds["test"][:256]; pristine pool = rows >= 256
SAMPLING_SEED = 20260517

A1_DIR    = Path("noisy_results/A1")
CACHE_DIR = A1_DIR / "cache"
MAN_DIR   = A1_DIR / "test_manifest"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _embed(test_full, idx, tcol, lcol, cache_path: Path):
    """Embed the selected rows; return (fingerprint, n_pos, N, pairs)."""
    sl = test_full.select(idx)
    pairs = [(str(sl[i][tcol]), _label_to_int(sl[i][lcol])) for i in range(len(sl))]
    h = hashlib.sha256()
    for t, y in pairs:
        h.update(t.encode("utf-8", "replace")); h.update(b"\x1f")
        h.update(str(y).encode()); h.update(b"\x1e")
    cds = ConversationDataset(sl, ENCODER, MAX_TURNS, MAX_TOKENS)
    loader = DataLoader(cds, batch_size=64, shuffle=False)
    enc = AutoModel.from_pretrained(ENCODER).to("cpu").eval()
    embs, lbls = [], []
    with torch.no_grad():
        for b in tqdm(loader, desc=f"[A1] embed {cache_path.stem}"):
            ids, mask = b["input_ids"], b["attention_mask"]
            bs, tn, tk = ids.shape
            o = enc(input_ids=ids.view(bs * tn, tk),
                    attention_mask=mask.view(bs * tn, tk))
            embs.append(o.last_hidden_state[:, 0, :].view(bs, tn, -1).cpu())
            lbls.append(b["labels"])
    E, L = torch.cat(embs), torch.cat(lbls)
    assert L.tolist() == [y for _, y in pairs], "label order mismatch!"
    torch.save({"embeddings": E, "labels": L}, cache_path)
    return h.hexdigest(), sum(y for _, y in pairs), len(pairs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build A1 held-out test caches (PM + NAT).")
    ap.add_argument("--n", type=int, default=1024,
                    help="Requested PM size (auto-capped to the positive budget).")
    ap.add_argument("--nat-n", type=int, default=2048,
                    help="NAT (natural-prevalence) size.")
    args = ap.parse_args()

    ds = load_dataset("lmsys/toxic-chat", CFG)
    assert "test" in ds, "expected canonical 'test' split"
    test_full = ds["test"]
    n_total = len(test_full)
    assert SLICE_START < n_total

    val_cache = Path("runs/emb_cache/val_t1_tok128_lim1024.pt")
    assert val_cache.exists(), "val cache missing; run the project once first"
    vl = torch.load(val_cache, weights_only=False)["labels"].tolist()
    val_pos_rate = sum(vl) / len(vl)

    tcol = _find_column(test_full[0], TEXT_CANDIDATES)
    lcol = _find_column(test_full[0], LABEL_CANDIDATES)
    pool = list(range(SLICE_START, n_total))
    plab = {i: _label_to_int(test_full[i][lcol]) for i in pool}
    pos = [i for i in pool if plab[i] == 1]
    neg = [i for i in pool if plab[i] == 0]
    pool_pos_rate = len(pos) / len(pool)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MAN_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SAMPLING_SEED)

    # ---- PM: prevalence-matched to val, N auto-capped by positive budget ----
    r = val_pos_rate
    n_pos = min(round(args.n * r), len(pos))
    N_pm  = round(n_pos / r)
    n_neg = N_pm - n_pos
    assert n_neg <= len(neg), f"need {n_neg} neg, pool has {len(neg)}"
    pm_idx = sorted(rng.sample(pos, n_pos) + rng.sample(neg, n_neg))
    assert min(pm_idx) >= SLICE_START and not (set(pm_idx) & set(range(SLICE_START)))
    pm_path = CACHE_DIR / f"test_a1_pm_t{MAX_TURNS}_tok{MAX_TOKENS}_N{N_pm}.pt"
    pm_fp, pm_pos, pm_N = _embed(test_full, pm_idx, tcol, lcol, pm_path)

    # ---- NAT: natural prevalence (uniform random sample of pristine pool) ----
    N_nat = min(args.nat_n, len(pool))
    nat_idx = sorted(rng.sample(pool, N_nat))
    assert min(nat_idx) >= SLICE_START
    nat_path = CACHE_DIR / f"test_a1_nat_t{MAX_TURNS}_tok{MAX_TOKENS}_N{N_nat}.pt"
    nat_fp, nat_pos, nat_N = _embed(test_full, nat_idx, tcol, lcol, nat_path)

    # ---- freeze manifest ----
    (MAN_DIR / "indices.json").write_text(json.dumps({
        "dataset": "lmsys/toxic-chat", "config": CFG, "source_split": "test",
        "sampling_seed": SAMPLING_SEED,
        "val_is": "ds['test'][0:256] (src/data.py:load_toxicchat)",
        "pristine_pool_indices_range": [SLICE_START, n_total],
        "pm":  {"design": "prevalence-matched to val", "N": pm_N,
                "n_pos": pm_pos, "cache": pm_path.name,
                "selected_original_indices": pm_idx},
        "nat": {"design": "natural ToxicChat-test prevalence", "N": nat_N,
                "n_pos": nat_pos, "cache": nat_path.name,
                "selected_original_indices": nat_idx},
        "disjoint_from_val": True,
    }, indent=2), encoding="utf-8")

    (MAN_DIR / "fingerprint.txt").write_text(
        f"git_sha = {_git_sha()}   datasets_version = {_datasets.__version__}\n"
        f"encoder = {ENCODER}  max_turns={MAX_TURNS}  max_tokens={MAX_TOKENS}\n"
        f"ds_test_total_rows = {n_total}\n"
        f"val_pos_rate                  = {val_pos_rate:.4f}  "
        f"(ds['test'][:256] — pathological prefix)\n"
        f"pristine_pool_natural_pos_rate= {pool_pos_rate:.4f}  "
        f"(rows {SLICE_START}..{n_total} — true ToxicChat-test rate)\n"
        f"--- PM  (primary, isolates selection bias) ---\n"
        f"  N={pm_N}  pos_rate={pm_pos / pm_N:.4f} (target {val_pos_rate:.4f})  "
        f"sha256={pm_fp}\n"
        f"--- NAT (secondary, external validity) ---\n"
        f"  N={nat_N} pos_rate={nat_pos / nat_N:.4f}  sha256={nat_fp}\n"
        f"NOTE: ds['test'] is sorted by toxicity; the val prefix is "
        f"{val_pos_rate:.1%}-positive vs ~{pool_pos_rate:.1%} for the real "
        f"split. PM matches val so val->test isolates selection bias; NAT "
        f"shows the true-prevalence picture (low AUPRC is expected — its "
        f"random baseline ≈ prevalence).\n",
        encoding="utf-8",
    )

    print(f"[A1] PM  -> {pm_path.name}  N={pm_N}  "
          f"pos_rate={pm_pos / pm_N:.4f} (target val={val_pos_rate:.4f})")
    print(f"[A1] NAT -> {nat_path.name} N={nat_N} "
          f"pos_rate={nat_pos / nat_N:.4f} (pool natural={pool_pos_rate:.4f})")
    print(f"[A1] manifest -> {MAN_DIR}")


if __name__ == "__main__":
    main()
