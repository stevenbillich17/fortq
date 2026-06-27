from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

import torch
import datasets as _datasets
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.data import (
    ConversationDataset, LABEL_CANDIDATES, TEXT_CANDIDATES,
    _find_column, _label_to_int, _normalize_turns,
)


SAMPLING_SEED = 20260523

ROOT = Path("experiments_truncation/trunc_1")
CACHE_DIR = ROOT / "cache"
MAN_DIR = ROOT / "manifest"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _token_counts(split, tcol: str, tokenizer, max_turns: int) -> list[int]:
    counts: list[int] = []
    for i in tqdm(range(len(split)), desc="[trunc_1] tokenise"):
        turns = _normalize_turns(split[i][tcol])[:max_turns]
        if not turns:
            turns = [""]
        counts.append(max(len(tokenizer.encode(t)) for t in turns))
    return counts


def _embed(split, idx: list[int], tcol: str, lcol: str,
           encoder_name: str, max_turns: int, max_tokens: int,
           cache_path: Path) -> tuple[str, int, int]:
    """Embed selected rows; return (sha256, n_pos, N)."""
    sl = split.select(idx)
    pairs = [(str(sl[i][tcol]), _label_to_int(sl[i][lcol])) for i in range(len(sl))]
    h = hashlib.sha256()
    for t, y in pairs:
        h.update(t.encode("utf-8", "replace"))
        h.update(b"\x1f")
        h.update(str(y).encode())
        h.update(b"\x1e")
    cds = ConversationDataset(sl, encoder_name, max_turns, max_tokens)
    loader = DataLoader(cds, batch_size=32, shuffle=False)
    enc = AutoModel.from_pretrained(encoder_name).to("cpu").eval()
    embs, lbls = [], []
    with torch.no_grad():
        for b in tqdm(loader, desc=f"[trunc_1] embed {cache_path.stem}"):
            ids, mask = b["input_ids"], b["attention_mask"]
            bs, tn, tk = ids.shape
            o = enc(input_ids=ids.view(bs * tn, tk),
                    attention_mask=mask.view(bs * tn, tk))
            embs.append(o.last_hidden_state[:, 0, :].view(bs, tn, -1).cpu())
            lbls.append(b["labels"])
    E, L = torch.cat(embs), torch.cat(lbls)
    assert L.tolist() == [y for _, y in pairs], "label order mismatch!"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embeddings": E, "labels": L}, cache_path)
    return h.hexdigest(), sum(y for _, y in pairs), len(pairs)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build trunc_1 in-budget caches.")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--dataset", default="lmsys/toxic-chat")
    ap.add_argument("--dataset-config", default="toxicchat0124")
    ap.add_argument("--max-turns", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="default = encoder.max_position_embeddings")
    ap.add_argument("--n-train", type=int, default=1024)
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--n-pm", type=int, default=1024,
                    help="Requested PM size (auto-capped by positive budget).")
    ap.add_argument("--n-nat", type=int, default=2048)
    cli = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(cli.encoder)
    cfg = AutoConfig.from_pretrained(cli.encoder)
    max_tokens = cli.max_tokens or int(cfg.max_position_embeddings)
    tag = f"t{cli.max_turns}_tok{max_tokens}"

    print(f"[trunc_1] encoder={cli.encoder}  max_tokens={max_tokens}  "
          f"max_turns={cli.max_turns}")
    print(f"[trunc_1] dataset={cli.dataset}  config={cli.dataset_config}")

    ds = load_dataset(cli.dataset, cli.dataset_config)
    assert "train" in ds and "test" in ds, "dataset must have train + test splits"
    tcol = _find_column(ds["train"][0], TEXT_CANDIDATES)
    lcol = _find_column(ds["train"][0], LABEL_CANDIDATES)

    train_tok = _token_counts(ds["train"], tcol, tokenizer, cli.max_turns)
    test_tok = _token_counts(ds["test"], tcol, tokenizer, cli.max_turns)
    train_inb = [i for i, n in enumerate(train_tok) if n <= max_tokens]
    test_inb = [i for i, n in enumerate(test_tok) if n <= max_tokens]
    print(f"[trunc_1] in-budget train={len(train_inb)}/{len(train_tok)}  "
          f"test={len(test_inb)}/{len(test_tok)}")

    # ---- train + val: deterministic prefix slices of the in-budget pools ----
    train_idx = train_inb[: cli.n_train]
    val_idx = test_inb[: cli.n_val]
    val_idx_set = set(val_idx)
    pool_idx = [i for i in test_inb if i not in val_idx_set]
    val_labels = [_label_to_int(ds["test"][i][lcol]) for i in val_idx]
    val_pos_rate = sum(val_labels) / len(val_labels)
    pool_labels = {i: _label_to_int(ds["test"][i][lcol]) for i in pool_idx}
    pool_pos = [i for i in pool_idx if pool_labels[i] == 1]
    pool_neg = [i for i in pool_idx if pool_labels[i] == 0]
    pool_pos_rate = len(pool_pos) / len(pool_idx) if pool_idx else 0.0
    print(f"[trunc_1] val N={len(val_idx)}  pos_rate={val_pos_rate:.4f}")
    print(f"[trunc_1] pristine pool N={len(pool_idx)} "
          f"pos={len(pool_pos)} neg={len(pool_neg)} pos_rate={pool_pos_rate:.4f}")

    # ---- PM (prevalence-matched to val), N capped by positive budget --------
    rng = random.Random(SAMPLING_SEED)
    r = val_pos_rate
    n_pos_pm = min(round(cli.n_pm * r), len(pool_pos))
    N_pm = round(n_pos_pm / r) if r > 0 else 0
    n_neg_pm = N_pm - n_pos_pm
    assert n_neg_pm <= len(pool_neg), \
        f"need {n_neg_pm} neg for PM, pool has {len(pool_neg)}"
    pm_idx = sorted(rng.sample(pool_pos, n_pos_pm) + rng.sample(pool_neg, n_neg_pm))
    # ---- NAT (natural prevalence, uniform sample of pool) -------------------
    N_nat = min(cli.n_nat, len(pool_idx))
    nat_idx = sorted(rng.sample(pool_idx, N_nat))

    # ---- disjointness sanity checks ----------------------------------------
    assert not (set(train_idx) & set()), "trivially true"
    assert not (set(pm_idx) & val_idx_set), "PM overlaps val"
    assert not (set(nat_idx) & val_idx_set), "NAT overlaps val"

    # ---- embed all four splits ---------------------------------------------
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MAN_DIR.mkdir(parents=True, exist_ok=True)
    train_path = CACHE_DIR / f"train_inbudget_{tag}_N{len(train_idx)}.pt"
    val_path = CACHE_DIR / f"val_inbudget_{tag}_N{len(val_idx)}.pt"
    pm_path = CACHE_DIR / f"test_pm_inbudget_{tag}_N{N_pm}.pt"
    nat_path = CACHE_DIR / f"test_nat_inbudget_{tag}_N{N_nat}.pt"

    train_fp, train_pos, _ = _embed(ds["train"], train_idx, tcol, lcol,
                                    cli.encoder, cli.max_turns, max_tokens, train_path)
    val_fp, val_pos, _ = _embed(ds["test"], val_idx, tcol, lcol,
                                cli.encoder, cli.max_turns, max_tokens, val_path)
    pm_fp, pm_pos, _ = _embed(ds["test"], pm_idx, tcol, lcol,
                              cli.encoder, cli.max_turns, max_tokens, pm_path)
    nat_fp, nat_pos, _ = _embed(ds["test"], nat_idx, tcol, lcol,
                                cli.encoder, cli.max_turns, max_tokens, nat_path)

    # ---- freeze manifest ---------------------------------------------------
    (MAN_DIR / "indices.json").write_text(json.dumps({
        "encoder": cli.encoder,
        "dataset": cli.dataset,
        "config": cli.dataset_config,
        "max_turns": cli.max_turns,
        "max_tokens": max_tokens,
        "sampling_seed": SAMPLING_SEED,
        "n_train_total": len(train_tok),
        "n_test_total": len(test_tok),
        "n_train_in_budget": len(train_inb),
        "n_test_in_budget": len(test_inb),
        "train": {"N": len(train_idx), "n_pos": train_pos,
                  "cache": train_path.name, "indices": train_idx},
        "val":   {"N": len(val_idx),   "n_pos": val_pos,
                  "cache": val_path.name,   "indices": val_idx},
        "pm":    {"design": "prevalence-matched to val (pristine pool)",
                  "N": N_pm, "n_pos": pm_pos,
                  "cache": pm_path.name, "indices": pm_idx},
        "nat":   {"design": "natural ToxicChat-test prevalence (pristine pool)",
                  "N": N_nat, "n_pos": nat_pos,
                  "cache": nat_path.name, "indices": nat_idx},
        "disjoint_pm_vs_val": True,
        "disjoint_nat_vs_val": True,
    }, indent=2), encoding="utf-8")

    (MAN_DIR / "fingerprint.txt").write_text(
        f"git_sha           = {_git_sha()}   datasets_version = {_datasets.__version__}\n"
        f"encoder           = {cli.encoder}  max_turns={cli.max_turns}  max_tokens={max_tokens}\n"
        f"dataset           = {cli.dataset}  config={cli.dataset_config}\n"
        f"train_in_budget   = {len(train_inb)}/{len(train_tok)}  "
        f"test_in_budget   = {len(test_inb)}/{len(test_tok)}\n"
        f"val_pos_rate      = {val_pos_rate:.4f}\n"
        f"pool_pos_rate     = {pool_pos_rate:.4f}  (true ToxicChat-test rate on in-budget pool)\n"
        f"--- train  ---  N={len(train_idx)}  pos_rate={train_pos/len(train_idx):.4f}  sha256={train_fp}\n"
        f"--- val    ---  N={len(val_idx)}    pos_rate={val_pos/len(val_idx):.4f}    sha256={val_fp}\n"
        f"--- PM     ---  N={N_pm}  pos_rate={pm_pos/max(N_pm,1):.4f} (target {val_pos_rate:.4f})  sha256={pm_fp}\n"
        f"--- NAT    ---  N={N_nat} pos_rate={nat_pos/max(N_nat,1):.4f}                      sha256={nat_fp}\n",
        encoding="utf-8",
    )

    print(f"\n[trunc_1] caches written under {CACHE_DIR}")
    print(f"[trunc_1] manifest written under {MAN_DIR}")


if __name__ == "__main__":
    main()
