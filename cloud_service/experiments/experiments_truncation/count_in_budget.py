from __future__ import annotations

import argparse

from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer
from tqdm import tqdm

from src.data import (
    LABEL_CANDIDATES, TEXT_CANDIDATES,
    _find_column, _label_to_int, _normalize_turns,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Count in-budget rows for trunc_1.")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--dataset", default="lmsys/toxic-chat")
    ap.add_argument("--dataset-config", default="toxicchat0124")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="Token budget (default: encoder.max_position_embeddings).")
    ap.add_argument("--max-turns", type=int, default=1)
    cli = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(cli.encoder)
    config = AutoConfig.from_pretrained(cli.encoder)
    max_tokens = cli.max_tokens or int(config.max_position_embeddings)
    print(f"[trunc_1] encoder={cli.encoder}  max_tokens={max_tokens}  max_turns={cli.max_turns}")
    print(f"[trunc_1] dataset={cli.dataset}  config={cli.dataset_config}")

    ds = load_dataset(cli.dataset, cli.dataset_config)
    pct = lambda counts, p: counts[min(int(p * len(counts)), len(counts) - 1)]

    for split_name in ds.keys():
        split = ds[split_name]
        tcol = _find_column(split[0], TEXT_CANDIDATES)
        lcol = _find_column(split[0], LABEL_CANDIDATES)
        n_total = len(split)
        in_budget_pos = 0
        n_pos_total = 0
        token_counts: list[int] = []
        in_budget_idx: list[int] = []

        for i in tqdm(range(n_total), desc=f"[count] {split_name}"):
            turns = _normalize_turns(split[i][tcol])[: cli.max_turns]
            if not turns:
                turns = [""]
            # Project tokenises each turn separately (one CLS+...+SEP per turn).
            # Filter on the worst-case turn length, since any over-budget turn truncates.
            counts = [len(tokenizer.encode(t)) for t in turns]
            n_tok = max(counts)
            token_counts.append(n_tok)
            y = _label_to_int(split[i][lcol])
            n_pos_total += y
            if n_tok <= max_tokens:
                in_budget_idx.append(i)
                in_budget_pos += y

        n_in_budget = len(in_budget_idx)
        rate_total = n_pos_total / n_total if n_total else 0.0
        rate_inb = in_budget_pos / n_in_budget if n_in_budget else 0.0
        sorted_counts = sorted(token_counts)
        print(f"\n[trunc_1] split = {split_name}")
        print(f"  total rows                 = {n_total}")
        print(f"  in-budget (<= {max_tokens})    = {n_in_budget}  ({100*n_in_budget/n_total:.1f}%)")
        print(f"  total positives            = {n_pos_total}  (rate {rate_total:.4f})")
        print(f"  in-budget positives        = {in_budget_pos}  (rate {rate_inb:.4f})")
        print(f"  token-count distribution   p50={pct(sorted_counts,0.50)}  "
              f"p75={pct(sorted_counts,0.75)}  p90={pct(sorted_counts,0.90)}  "
              f"p99={pct(sorted_counts,0.99)}  max={sorted_counts[-1]}")

    print("\n[trunc_1] tip: run `build_cache.py` next to embed these rows.")


if __name__ == "__main__":
    main()
