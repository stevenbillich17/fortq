from __future__ import annotations

import csv
import datetime as dt
import math
import re
import subprocess
from pathlib import Path

import torch

from .embed     import EmbeddingDataset, build_embedding_cache
from .metrics   import compute_metrics
from .model_emb import EmbeddingClassifier


# --- config -----------------------------------------------------------------

CSV_PATH       = Path("noisy_results/csv/exp1_training_noise_sweep.csv")
BASELINE_DIR   = Path("runs")
NOISY_DIR      = Path("noisy_results/checkpoints")
LOG_PATH       = Path("noisy_results/exp1_run.log")
EPOCHS_PER_RUN = 12

# (noise_param, seed) combos to backfill. p=1e-2 s2 omitted (will be retrained).
COMBOS: list[tuple[float, int]] = [
    (0.0,   0), (0.0,   1), (0.0,   2),
    (1e-3,  0), (1e-3,  1), (1e-3,  2),
    (5e-3,  0), (5e-3,  1), (5e-3,  2),
    (1e-2,  0), (1e-2,  1),
]

CSV_COLUMNS = [
    "experiment", "model", "seed", "n_qubits",
    "noise_type", "noise_param", "eval_noise_p", "repeat",
    "val_auprc", "val_precision", "val_recall", "val_f1",
    "val_ece", "val_brier", "threshold",
    "best_epoch", "train_loss_final", "train_time_per_epoch",
    "time_seconds", "git_sha", "timestamp",
]


# --- helpers ----------------------------------------------------------------

def _p_tag(p: float) -> str:
    if p == 0:
        return "p0"
    e = int(math.floor(math.log10(p)))
    mant = round(p / (10 ** e), 10)
    if abs(mant - int(round(mant))) < 1e-9:
        return f"p{int(round(mant))}e{e}"
    return f"p{mant:g}e{e}"


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def _ckpt_path(p: float, seed: int) -> Path:
    if p == 0:
        return BASELINE_DIR / f"emb_vqc-claqs_s{seed}.pt"
    return NOISY_DIR / f"emb_vqc-claqs_{_p_tag(p)}_s{seed}.pt"


def _parse_log() -> dict[tuple[float, int], dict]:
    """Return {(p, seed): {'best_epoch', 'train_loss_final', 'time_seconds'}} from exp1_run.log."""
    if not LOG_PATH.exists():
        return {}
    log = LOG_PATH.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"(\[run_exp1\] ===== TRAIN .*? =====)", log)
    banner_re = re.compile(r"TRAIN\s+p=([0-9.e\-+]+)\s+seed=(\d+)")
    ep_re = re.compile(
        r"Ep (\d+)/(\d+) \| train loss=([0-9.]+) f1=[0-9.]+ \| "
        r"val loss=[0-9.]+ p=[0-9.]+ r=[0-9.]+ f1=[0-9.]+ auprc=([0-9.]+) \(thr=[0-9.]+\)"
    )
    done_re = re.compile(
        r"\[run_exp1\] DONE\s+p=([0-9.e\-+]+)\s+seed=(\d+)\s+auprc=([0-9.]+)\s+elapsed=([0-9.]+)"
    )
    out: dict[tuple[float, int], dict] = {}
    for i in range(1, len(parts), 2):
        banner = parts[i]
        body   = parts[i + 1] if i + 1 < len(parts) else ""
        m_b = banner_re.search(banner)
        if not m_b:
            continue
        p    = float(m_b.group(1))
        seed = int(m_b.group(2))
        eps  = ep_re.findall(body)
        if not eps:
            continue
        best_epoch, best_auprc = None, -1.0
        for ep in eps:
            ep_num = int(ep[0]); auprc = float(ep[3])
            if auprc > best_auprc:
                best_auprc = auprc; best_epoch = ep_num
        last_train_loss = float(eps[-1][2])
        m_done = done_re.search(body)
        time_sec_min = float(m_done.group(4)) * 60.0 if m_done else None
        out[(p, seed)] = {
            "best_epoch":       best_epoch,
            "train_loss_final": last_train_loss,
            "epochs_logged":    len(eps),
            "time_seconds":     time_sec_min,
        }
    return out


def _load_existing_csv() -> dict[tuple[float, int], dict]:
    """Map (noise_param, seed) -> existing row dict (so we can preserve time_seconds)."""
    if not CSV_PATH.exists():
        return {}
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        return {
            (float(row["noise_param"]), int(row["seed"])): row
            for row in rdr
        }


def _build_model(ckpt: dict, device: torch.device) -> EmbeddingClassifier:
    cfg = ckpt["args"]
    model = EmbeddingClassifier(
        bert_dim   = 768,
        proj_dim   = cfg.get("proj_dim", 32),
        hidden_dim = cfg.get("hidden_dim", 8),
        n_qubits   = cfg.get("n_qubits", 8),
        q_layers   = cfg.get("q_layers", 2),
        q_depth    = cfg.get("q_depth", 3),
        model_type = ckpt["model_type"],
        n_uploads  = cfg.get("n_uploads", 4),
        n_measure  = cfg.get("n_measure", 2),
        n_chunks   = cfg.get("n_chunks", 4),
        noise_type = cfg.get("noise_type", "none"),
        noise_p    = cfg.get("noise_p", 0.0),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _val_metrics(model, embeds: torch.Tensor, labels: list[int], batch: int = 32):
    probs: list[float] = []
    for start in range(0, embeds.shape[0], batch):
        chunk  = embeds[start:start + batch]
        logits = model(chunk)
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return compute_metrics(labels, probs)


# --- main -------------------------------------------------------------------

def main() -> None:
    device = torch.device("cpu")
    sha    = _git_sha()
    print(f"[backfill] device = {device}  sha = {sha}")
    print(f"[backfill] {len(COMBOS)} combo(s) to process")

    _, val_cache = build_embedding_cache(
        encoder_name   = "distilbert-base-uncased",
        dataset_config = "toxicchat0124",
        max_turns      = 1,
        max_tokens     = 128,
        out_dir        = "runs/emb_cache",
        limit          = 1024,
        device_str     = "cpu",
    )
    val_ds = EmbeddingDataset(val_cache)
    labels = val_ds.get_labels()
    embeds = val_ds.embeddings.to(device)

    log_data = _parse_log()
    print(f"[backfill] log parsed: {len(log_data)} training run(s) found")

    old_rows = _load_existing_csv()
    print(f"[backfill] existing CSV had {len(old_rows)} row(s)")

    rows_out: list[dict] = []
    for p, seed in COMBOS:
        ck_path = _ckpt_path(p, seed)
        if not ck_path.exists():
            print(f"[backfill] SKIP (p={p}, seed={seed}): ckpt missing at {ck_path}")
            continue

        print(f"[backfill] (p={p}, seed={seed}) -> {ck_path.name}")
        ckpt  = torch.load(ck_path, map_location=device, weights_only=False)
        model = _build_model(ckpt, device)
        m     = _val_metrics(model, embeds, labels)

        # Sanity: val_auprc should match what was saved (defensive log).
        saved_auprc = float(ckpt.get("best_auprc", 0.0))
        if abs(m.auprc - saved_auprc) > 5e-3:
            print(f"   [warn] auprc drift: fresh={m.auprc:.4f}  saved={saved_auprc:.4f}")

        # Authoritative source for each column.
        log_entry = log_data.get((p, seed), {})
        old_row   = old_rows.get((p, seed), {})

        time_seconds = ""
        if log_entry.get("time_seconds") is not None:
            time_seconds = round(log_entry["time_seconds"], 2)
        elif old_row.get("time_seconds"):
            try:
                time_seconds = round(float(old_row["time_seconds"]), 2)
            except (TypeError, ValueError):
                time_seconds = ""

        train_time_per_epoch = ""
        if isinstance(time_seconds, (int, float)) and time_seconds != "":
            train_time_per_epoch = round(time_seconds / EPOCHS_PER_RUN, 2)

        best_epoch       = log_entry.get("best_epoch") or ckpt.get("best_epoch") or ""
        train_loss_final = log_entry.get("train_loss_final")
        if train_loss_final is not None:
            train_loss_final = round(train_loss_final, 6)
        else:
            train_loss_final = ""

        rows_out.append({
            "experiment":           "exp1_training_noise_sweep",
            "model":                "vqc-claqs",
            "seed":                 seed,
            "n_qubits":             int(ckpt["args"].get("n_qubits", 8)),
            "noise_type":           "depolarizing",
            "noise_param":          p,
            "eval_noise_p":         "",
            "repeat":               0,
            "val_auprc":            round(saved_auprc, 6),
            "val_precision":        round(float(ckpt.get("val_precision", 0.0)), 6),
            "val_recall":           round(float(ckpt.get("val_recall", 0.0)), 6),
            "val_f1":               round(float(ckpt.get("val_f1", 0.0)), 6),
            "val_ece":              round(float(m.ece), 6),
            "val_brier":            round(float(m.brier), 6),
            "threshold":            round(float(ckpt.get("val_threshold", 0.0)), 6),
            "best_epoch":           best_epoch,
            "train_loss_final":     train_loss_final,
            "train_time_per_epoch": train_time_per_epoch,
            "time_seconds":         time_seconds,
            "git_sha":              sha,
            "timestamp":            dt.datetime.now().isoformat(timespec="seconds"),
        })

        del model

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    print(f"\n[backfill] wrote {len(rows_out)} row(s) to {CSV_PATH}")


if __name__ == "__main__":
    main()
