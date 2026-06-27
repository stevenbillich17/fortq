from __future__ import annotations

import argparse

import torch
from transformers import AutoTokenizer

from .model import BertQLSTMClassifier


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--text", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["args"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["encoder"])
    model = BertQLSTMClassifier(
        encoder_name=cfg["encoder"],
        proj_dim=cfg["proj_dim"],
        hidden_dim=cfg["hidden_dim"],
        n_qubits=cfg["n_qubits"],
        q_layers=cfg["q_layers"],
        freeze_bert=True,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Single message as one-turn conversation; pad remaining turns.
    turns = [args.text] + [""] * (cfg["max_turns"] - 1)
    enc = tokenizer(
        turns,
        padding="max_length",
        truncation=True,
        max_length=cfg["max_tokens"],
        return_tensors="pt",
    )

    with torch.no_grad():
        logits = model(
            input_ids=enc["input_ids"].unsqueeze(0),
            attention_mask=enc["attention_mask"].unsqueeze(0),
        )
        prob = torch.softmax(logits, dim=-1)[0, 1].item()

    print(f"malicious_probability={prob:.4f}")
    print("prediction=malicious" if prob >= 0.5 else "prediction=benign")


if __name__ == "__main__":
    main()
