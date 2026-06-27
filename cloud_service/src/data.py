from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import AutoTokenizer


TEXT_CANDIDATES = [
    "user_input",
    "text",
    "query",
    "prompt",
    "conversation",
    "messages",
    "input",
]

LABEL_CANDIDATES = [
    "toxicity",
    "toxic",
    "label",
    "is_toxic",
    "moderation_label",
]


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


def _find_column(row: dict[str, Any], candidates: list[str]) -> str:
    for name in candidates:
        if name in row:
            return name
    raise KeyError(
        f"Could not infer column. Available columns: {list(row.keys())}. "
        f"Tried: {candidates}"
    )


def _label_to_int(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return int(value > 0)
    if isinstance(value, float):
        return int(value > 0.5)

    s = str(value).strip().lower()
    if s in {"1", "true", "toxic", "malicious", "unsafe", "positive", "yes"}:
        return 1
    if s in {"0", "false", "non-toxic", "nontoxic", "benign", "safe", "negative", "no"}:
        return 0

    raise ValueError(f"Cannot convert label to int: {value!r}")


def _normalize_turns(value: Any) -> list[str]:
    """
    Converts a single string or a structured conversation into a list of turns.
    ToxicChat is single-turn (user_input only); this keeps the project ready
    for DICES/ParlAI-style multi-turn data.
    """
    if value is None:
        return [""]

    if isinstance(value, str):
        return [value]

    if isinstance(value, list):
        turns: list[str] = []
        for item in value:
            if isinstance(item, str):
                turns.append(item)
            elif isinstance(item, dict):
                content = (
                    item.get("content")
                    or item.get("text")
                    or item.get("utterance")
                    or str(item)
                )
                role = item.get("role")
                turns.append(f"{role}: {content}" if role else str(content))
            else:
                turns.append(str(item))
        return turns or [""]

    return [str(value)]


class ConversationDataset(Dataset):
    def __init__(
        self,
        hf_split,
        tokenizer_name: str,
        max_turns: int,
        max_tokens: int,
    ) -> None:
        self.data = hf_split
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_turns = max_turns
        self.max_tokens = max_tokens

        sample = self.data[0]
        self.text_col  = _find_column(sample, TEXT_CANDIDATES)
        self.label_col = _find_column(sample, LABEL_CANDIDATES)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.data[idx]

        turns = _normalize_turns(row[self.text_col])[: self.max_turns]
        if len(turns) < self.max_turns:
            turns += [""] * (self.max_turns - len(turns))

        enc = self.tokenizer(
            turns,
            padding="max_length",
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        )

        return {
            "input_ids":      enc["input_ids"],        # [turns, tokens]
            "attention_mask": enc["attention_mask"],   # [turns, tokens]
            "labels": torch.tensor(
                _label_to_int(row[self.label_col]), dtype=torch.long
            ),
        }

    def get_labels(self) -> list[int]:
        """Return all integer labels — used to compute class weights and samplers."""
        return [_label_to_int(self.data[i][self.label_col]) for i in range(len(self.data))]


def load_toxicchat(
    tokenizer_name: str,
    max_turns: int,
    max_tokens: int,
    limit: int | None = None,
    dataset_config: str = "toxicchat0124",
) -> tuple[ConversationDataset, ConversationDataset]:
    ds = load_dataset("lmsys/toxic-chat", dataset_config)

    if "test" in ds:
        train_split = ds["train"]
        val_split   = ds["test"]
    else:
        split = ds["train"].train_test_split(test_size=0.2, seed=42)
        train_split = split["train"]
        val_split   = split["test"]

    if limit is not None:
        train_split = train_split.select(range(min(limit, len(train_split))))
        val_limit   = max(64, limit // 4)
        val_split   = val_split.select(range(min(val_limit, len(val_split))))

    train = ConversationDataset(train_split, tokenizer_name, max_turns, max_tokens)
    val   = ConversationDataset(val_split,   tokenizer_name, max_turns, max_tokens)
    return train, val
