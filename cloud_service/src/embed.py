from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel

from .data import load_toxicchat


class EmbeddingDataset(Dataset):
    """
    Wraps a pre-computed BERT CLS embedding cache.

    Each item: {"embedding": [turns, bert_dim], "label": scalar long}
    """

    def __init__(self, cache_path: str | Path) -> None:
        data = torch.load(cache_path, weights_only=False)
        self.embeddings: torch.Tensor = data["embeddings"]  # [N, turns, bert_dim]
        self.labels:     torch.Tensor = data["labels"]      # [N]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"embedding": self.embeddings[idx], "label": self.labels[idx]}

    def get_labels(self) -> list[int]:
        return self.labels.tolist()


@torch.no_grad()
def build_embedding_cache(
    encoder_name:   str,
    dataset_config: str,
    max_turns:      int,
    max_tokens:     int,
    out_dir:        str | Path,
    limit:          int | None = None,
    batch_size:     int        = 64,
    device_str:     str        = "cpu",
) -> tuple[Path, Path]:
    """
    Run BERT once over the dataset and cache CLS embeddings to disk.

    If cache files already exist for the given settings, skip the pass and
    return the paths directly — so repeated runs are fast.

    Returns (train_cache_path, val_cache_path).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tag        = f"t{max_turns}_tok{max_tokens}"
    lim        = f"_lim{limit}" if limit is not None else ""
    train_path = out_dir / f"train_{tag}{lim}.pt"
    val_path   = out_dir / f"val_{tag}{lim}.pt"

    if train_path.exists() and val_path.exists():
        print(f"[embed] Cache hit -> {train_path.name}, {val_path.name}")
        return train_path, val_path

    device = torch.device(device_str)
    print(f"[embed] Building embedding cache on {device} …")
    encoder = AutoModel.from_pretrained(encoder_name).to(device)
    encoder.eval()

    train_ds, val_ds = load_toxicchat(
        tokenizer_name = encoder_name,
        max_turns      = max_turns,
        max_tokens     = max_tokens,
        limit          = limit,
        dataset_config = dataset_config,
    )

    for ds, path, split_name in [
        (train_ds, train_path, "train"),
        (val_ds,   val_path,   "val"),
    ]:
        loader   = DataLoader(ds, batch_size=batch_size, shuffle=False)
        emb_list: list[torch.Tensor] = []
        lbl_list: list[torch.Tensor] = []

        for batch in tqdm(loader, desc=f"[embed] {split_name}"):
            ids  = batch["input_ids"].to(device)       # [B, turns, tokens]
            mask = batch["attention_mask"].to(device)
            lbl  = batch["labels"]

            bsz, turns, tokens = ids.shape
            out = encoder(
                input_ids      = ids.view(bsz * turns, tokens),
                attention_mask = mask.view(bsz * turns, tokens),
            )
            cls = out.last_hidden_state[:, 0, :]       # [B*turns, bert_dim]
            cls = cls.view(bsz, turns, -1).cpu()       # [B, turns, bert_dim]
            emb_list.append(cls)
            lbl_list.append(lbl)

        embeddings = torch.cat(emb_list, dim=0)        # [N, turns, bert_dim]
        labels     = torch.cat(lbl_list, dim=0)        # [N]
        torch.save({"embeddings": embeddings, "labels": labels}, path)
        print(f"[embed] Saved {split_name} -> {path.name}  {tuple(embeddings.shape)}")

    del encoder
    return train_path, val_path
