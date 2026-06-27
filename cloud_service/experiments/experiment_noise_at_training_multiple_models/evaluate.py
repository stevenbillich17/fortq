
from __future__ import annotations

import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score

ROOT = Path("experiment_noise_at_training_multiple_models")
CACHE_DIR = Path("experiment_multiple_models") / "cache"
MANIFEST_PATH = Path("experiments_truncation") / "trunc_1" / "manifest" / "indices.json"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
TRAIN_CSV = RESULTS_DIR / "noise_sweep_train.csv"
EVAL_CSV = RESULTS_DIR / "noise_sweep_eval.csv"
DEGRADATION_CSV = RESULTS_DIR / "noise_degradation.csv"
MATCHED_CSV = RESULTS_DIR / "matched_control_noise.csv"
NSI_CSV = RESULTS_DIR / "nsi_table.csv"

BOOT = 2000
RNG_SEED = 42

EVAL_COLUMNS = [
    "encoder", "model", "noise_type", "noise_p", "fold", "split",
    "auprc", "f1", "precision", "recall", "threshold",
]

DEGRADATION_COLUMNS = [
    "encoder", "model", "noise_type", "noise_p",
    "pm_auprc_mean", "pm_auprc_std", "pm_auprc_folds",
    "nat_auprc_mean", "nat_auprc_std",
]

MATCHED_COLUMNS = [
    "encoder", "noise_type", "noise_p", "n_pairs",
    "delta_pm_mean", "delta_pm_std",
    "ci_lo", "ci_hi", "perm_p", "cohens_dz",
    "boot_excludes_zero", "verdict",
]

NSI_COLUMNS = [
    "encoder", "model", "noise_sensitivity_index",
    "r_squared", "noise_p_star",
]


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def _load_manifest():
    with open(MANIFEST_PATH) as f:
        return json.load(f)


def _load_split_cache(encoder: str, prefix: str):
    """Return (embeddings, labels) tensors for a named split."""
    import glob
    matches = sorted(glob.glob(
        str(CACHE_DIR / encoder / f"{prefix}_*.pt")
    ))
    if not matches:
        raise FileNotFoundError(
            f"No cache for encoder={encoder} prefix={prefix} in {CACHE_DIR}"
        )
    data = torch.load(matches[-1], map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        return data["embeddings"], data["labels"]
    # EmbeddingDataset .pt format
    from src.embed import EmbeddingDataset
    ds = EmbeddingDataset(Path(matches[-1]))
    embs   = torch.stack([ds[i]["embedding"].squeeze(0) for i in range(len(ds))])
    labels = torch.tensor(ds.get_labels())
    return embs, labels


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _probs_for_split(model, embs: torch.Tensor, batch_size: int = 32) -> np.ndarray:
    model.eval()
    probs_all = []
    with torch.no_grad():
        for i in range(0, len(embs), batch_size):
            batch = embs[i : i + batch_size]
            # EmbeddingClassifier expects [batch, turns, bert_dim]; turns=1
            batch = batch.unsqueeze(1) if batch.ndim == 2 else batch
            logits = model(batch)
            p = torch.softmax(logits, dim=-1)[:, 1]
            probs_all.append(p.cpu().numpy())
    return np.concatenate(probs_all)


def _load_model_from_ckpt(ckpt_path: Path):
    from src.model_emb import EmbeddingClassifier
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a    = ckpt["args"]   # dict from vars(args) saved by train_emb.train_one
    # Evaluate on clean test set (noise_p=0) regardless of training noise level.
    # The weights remain as trained; only the eval forward pass is noiseless.
    model = EmbeddingClassifier(
        bert_dim   = a.get("bert_dim", 768),
        proj_dim   = a.get("proj_dim", 256),
        hidden_dim = a.get("hidden_dim", 8),
        n_qubits   = a.get("n_qubits", 8),
        q_layers   = a.get("q_layers", 8),
        q_depth    = a.get("q_depth", 8),
        model_type = a["model_type"],
        n_uploads  = a.get("n_uploads", 4),
        n_measure  = a.get("n_measure", 2),
        n_chunks   = a.get("n_chunks", 1),
        noise_type = "none",   # clean eval
        noise_p    = 0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Bootstrap + permutation
# ---------------------------------------------------------------------------

def _bootstrap_ci(arr: np.ndarray, boot: int = BOOT, rng_seed: int = RNG_SEED):
    rng = np.random.default_rng(rng_seed)
    means = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, boot: int = BOOT, rng_seed: int = RNG_SEED
):
    """95 % CI on mean(a - b) via paired bootstrap over fold/seed observations."""
    diffs = a - b
    rng = np.random.default_rng(rng_seed)
    means = [rng.choice(diffs, size=len(diffs), replace=True).mean() for _ in range(boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi), float(np.mean(diffs))


def _permutation_p(a: np.ndarray, b: np.ndarray, n_perm: int = BOOT, rng_seed: int = RNG_SEED):
    obs = float(np.mean(a - b))
    rng = np.random.default_rng(rng_seed)
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=len(a))
        count += abs((signs * (a - b)).mean()) >= abs(obs)
    return (count + 1) / (n_perm + 1)


def _cohens_dz(a: np.ndarray, b: np.ndarray) -> float:
    diffs = a - b
    std   = float(np.std(diffs, ddof=1))
    if std < 1e-12:
        return 0.0
    return float(np.mean(diffs)) / std


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_noise_p_from_name(name: str) -> float:
    """Extract noise_p from checkpoint filename, e.g. '...p001...' → 0.001."""
    import re
    m = re.search(r'_p(\d+)_', name)
    if not m:
        return 0.0
    s = m.group(1)
    if s == "000":
        return 0.0
    # Reconstruct: "001" → 0.001, "01" → 0.01, "1" → 0.1, "002" → 0.002
    return float("0." + s)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not TRAIN_CSV.exists():
        print(f"[ns/eval] !! {TRAIN_CSV} not found — run train.py first.")
        return

    # Load training CSV to know which (encoder, model, noise_p, fold) cells exist
    import csv as _csv
    cells = []
    with open(TRAIN_CSV, newline="", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            if row.get("ckpt"):
                cells.append(row)

    if not cells:
        print("[ns/eval] No rows in train CSV — nothing to evaluate.")
        return

    print(f"[ns/eval] Found {len(cells)} training rows to evaluate.")

    # Group by encoder to load caches once per encoder
    from itertools import groupby
    cells_by_enc = defaultdict(list)
    for row in cells:
        cells_by_enc[row["encoder"]].append(row)

    eval_rows = []
    degradation: dict[tuple, list] = defaultdict(list)  # (enc, model, noise_p) → [pm_auprc]
    q3_pm: dict[tuple, list] = defaultdict(list)         # (enc, noise_p) → [pm_auprc]
    c1_pm: dict[tuple, list] = defaultdict(list)

    eval_fh = EVAL_CSV.open("w", newline="", encoding="utf-8")
    eval_w = csv.DictWriter(eval_fh, fieldnames=EVAL_COLUMNS)
    eval_w.writeheader()

    for enc_name, enc_rows in cells_by_enc.items():
        try:
            pm_embs,  pm_labels  = _load_split_cache(enc_name, "pm")
            nat_embs, nat_labels = _load_split_cache(enc_name, "nat")
        except FileNotFoundError as e:
            print(f"[ns/eval] !! skipping encoder={enc_name}: {e}")
            continue

        pm_labels_np  = np.array(pm_labels.tolist())
        nat_labels_np = np.array(nat_labels.tolist())

        print(f"\n[ns/eval] === encoder={enc_name}  PM N={len(pm_labels_np)}  "
              f"NAT N={len(nat_labels_np)} ===")

        for row in enc_rows:
            ckpt_path = CKPT_DIR / row["ckpt"]
            if not ckpt_path.exists():
                print(f"[ns/eval] !! checkpoint not found: {ckpt_path.name}, skipping")
                continue

            try:
                model, ckpt = _load_model_from_ckpt(ckpt_path)
            except Exception as exc:
                print(f"[ns/eval] !! failed to load {ckpt_path.name}: {exc}")
                continue

            threshold = float(ckpt.get("val_threshold", 0.5))
            model_type = row["model"]
            noise_p = float(row["noise_p"])
            noise_type = row["noise_type"]
            fold = int(row["fold"])

            for split_name, embs, labels_np in [
                ("pm",  pm_embs,  pm_labels_np),
                ("nat", nat_embs, nat_labels_np),
            ]:
                probs = _probs_for_split(model, embs)
                auprc = float(average_precision_score(labels_np, probs))
                preds = (probs >= threshold).astype(int)
                tp = int(((preds == 1) & (labels_np == 1)).sum())
                fp = int(((preds == 1) & (labels_np == 0)).sum())
                fn = int(((preds == 0) & (labels_np == 1)).sum())
                prec = tp / (tp + fp + 1e-9)
                rec  = tp / (tp + fn + 1e-9)
                f1   = 2 * prec * rec / (prec + rec + 1e-9)

                eval_w.writerow({
                    "encoder": enc_name, "model": model_type,
                    "noise_type": noise_type, "noise_p": noise_p,
                    "fold": fold, "split": split_name,
                    "auprc": round(auprc, 6),
                    "f1": round(f1, 6),
                    "precision": round(prec, 6),
                    "recall": round(rec, 6),
                    "threshold": round(threshold, 6),
                })
                eval_fh.flush()

                key = (enc_name, model_type, noise_p)
                if split_name == "pm":
                    degradation[key].append(auprc)
                    if model_type == "vqc-claqs":
                        q3_pm[(enc_name, noise_p)].append(auprc)
                    elif model_type == "vqc-claqs-classical":
                        c1_pm[(enc_name, noise_p)].append(auprc)

            print(
                f"[ns/eval] {enc_name} {model_type} noise_p={noise_p} "
                f"fold={fold}  PM AUPRC={degradation[(enc_name,model_type,noise_p)][-1]:.4f}"
            )

    eval_fh.close()
    print(f"[ns/eval] Eval CSV -> {EVAL_CSV}")

    # -----------------------------------------------------------------------
    # Degradation table
    # -----------------------------------------------------------------------
    deg_rows = []
    for (enc, model, noise_p), pm_list in sorted(degradation.items()):
        nat_key = (enc, model, noise_p)
        # NAT collected above only for pm; re-read from eval CSV for nat
        deg_rows.append({
            "encoder": enc, "model": model,
            "noise_type": "depolarizing" if noise_p > 0 else "none",
            "noise_p": noise_p,
            "pm_auprc_mean": round(float(np.mean(pm_list)), 6),
            "pm_auprc_std":  round(float(np.std(pm_list, ddof=1)) if len(pm_list) > 1 else 0.0, 6),
            "pm_auprc_folds": len(pm_list),
            "nat_auprc_mean": "",
            "nat_auprc_std":  "",
        })

    with open(DEGRADATION_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DEGRADATION_COLUMNS)
        w.writeheader()
        w.writerows(deg_rows)
    print(f"[ns/eval] Degradation CSV -> {DEGRADATION_CSV}")

    # -----------------------------------------------------------------------
    # Matched control: Δ_PM(Q3 − C1) at each noise level
    # -----------------------------------------------------------------------
    matched_rows = []
    encoders = sorted(set(enc for enc, _ in q3_pm.keys()))
    noise_levels = sorted(set(np_val for _, np_val in q3_pm.keys()))

    for enc in encoders:
        for noise_p in noise_levels:
            q3_vals = np.array(q3_pm.get((enc, noise_p), []))
            c1_vals = np.array(c1_pm.get((enc, noise_p), []))
            n = min(len(q3_vals), len(c1_vals))
            if n < 2:
                continue
            q3_vals = q3_vals[:n]
            c1_vals = c1_vals[:n]

            lo, hi, delta_mean = _paired_bootstrap_ci(q3_vals, c1_vals)
            perm_p = _permutation_p(q3_vals, c1_vals)
            dz     = _cohens_dz(q3_vals, c1_vals)
            excludes_zero = (lo > 0 or hi < 0)

            verdict = (
                "quantum better"  if (delta_mean > 0 and excludes_zero and perm_p < 0.05) else
                "classical better" if (delta_mean < 0 and excludes_zero and perm_p < 0.05) else
                "tied"
            )
            matched_rows.append({
                "encoder": enc, "noise_type": "depolarizing" if noise_p > 0 else "none",
                "noise_p": noise_p, "n_pairs": n,
                "delta_pm_mean": round(delta_mean, 6),
                "delta_pm_std":  round(float(np.std(q3_vals - c1_vals, ddof=1)), 6),
                "ci_lo": round(lo, 6), "ci_hi": round(hi, 6),
                "perm_p": round(perm_p, 4),
                "cohens_dz": round(dz, 3),
                "boot_excludes_zero": excludes_zero,
                "verdict": verdict,
            })

    with open(MATCHED_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MATCHED_COLUMNS)
        w.writeheader()
        w.writerows(matched_rows)
    print(f"[ns/eval] Matched control CSV -> {MATCHED_CSV}")

    # -----------------------------------------------------------------------
    # Noise sensitivity index (NSI) — linear regression on log noise_p vs AUPRC
    # -----------------------------------------------------------------------
    nsi_rows = []
    all_models = sorted(set(model for _, model, _ in degradation.keys()))
    for enc in encoders:
        for model in all_models:
            pts = sorted(
                [(np_val, np.mean(degradation[(enc, model, np_val)]))
                 for np_val in noise_levels
                 if (enc, model, np_val) in degradation and np_val > 0],
                key=lambda x: x[0]
            )
            if len(pts) < 3:
                continue
            log_p = np.log10([x[0] for x in pts])
            auprc = np.array([x[1] for x in pts])
            # Linear regression: AUPRC = a + b*log10(noise_p)
            b, a = np.polyfit(log_p, auprc, 1)

            # R²
            auprc_pred = a + b * log_p
            ss_res = float(np.sum((auprc - auprc_pred) ** 2))
            ss_tot = float(np.sum((auprc - auprc.mean()) ** 2))
            r2 = 1.0 - ss_res / (ss_tot + 1e-12)

            # noise_p* — smallest noise_p where AUPRC drops 2σ below clean baseline
            clean_auprc = np.mean(degradation.get((enc, model, 0.0), [np.nan]))
            clean_std   = np.std(degradation.get((enc, model, 0.0), [0.0]), ddof=1)
            noise_p_star = None
            for np_val, ap in pts:
                if ap < clean_auprc - 2 * clean_std:
                    noise_p_star = np_val
                    break

            nsi_rows.append({
                "encoder": enc, "model": model,
                "noise_sensitivity_index": round(float(b), 6),
                "r_squared": round(float(r2), 4),
                "noise_p_star": noise_p_star if noise_p_star is not None else ">max",
            })

    with open(NSI_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=NSI_COLUMNS)
        w.writeheader()
        w.writerows(nsi_rows)
    print(f"[ns/eval] NSI table -> {NSI_CSV}")

    # -----------------------------------------------------------------------
    # Figures
    # -----------------------------------------------------------------------
    _plot_degradation_curves(degradation, noise_levels, encoders, all_models)
    _plot_matched_control(matched_rows, noise_levels, encoders)
    print("[ns/eval] Figures saved.")


def _plot_degradation_curves(degradation, noise_levels, encoders, models):
    HEAD_STYLES = {
        "qnn":                  dict(color="#e41a1c", ls="-",  marker="o",  label="Q1 qnn"),
        "vqc-amp":              dict(color="#377eb8", ls="-",  marker="s",  label="Q2 vqc-amp"),
        "vqc-claqs":            dict(color="#4daf4a", ls="-",  marker="^",  label="Q3 vqc-claqs"),
        "vqc-claqs-classical":  dict(color="#000000", ls="--", marker="D",  label="C1 classical"),
        "mlp":                  dict(color="#984ea3", ls=":",  marker="v",  label="B1 mlp"),
        "linear":               dict(color="#ff7f00", ls=":",  marker="p",  label="B2 linear"),
    }

    n_enc = len(encoders)
    fig, axes = plt.subplots(1, n_enc, figsize=(6 * n_enc, 5), sharey=True)
    if n_enc == 1:
        axes = [axes]

    for ax, enc in zip(axes, encoders):
        for model in models:
            style = HEAD_STYLES.get(model, dict(color="gray", ls="-", marker=".", label=model))
            xs, ys, errs = [], [], []
            for np_val in noise_levels:
                key = (enc, model, np_val)
                if key not in degradation:
                    continue
                vals = degradation[key]
                xs.append(np_val if np_val > 0 else 1e-4)
                ys.append(float(np.mean(vals)))
                errs.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)

            if not xs:
                continue
            ax.errorbar(
                xs, ys, yerr=errs,
                color=style["color"], ls=style["ls"],
                marker=style["marker"], capsize=3, markersize=5,
                label=style["label"],
            )

        ax.set_xscale("log")
        ax.set_xlabel("noise_p (log scale)", fontsize=11)
        ax.set_title(enc.replace("_onnx", "").replace("_", "\n"), fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)

    axes[0].set_ylabel("PM AUPRC (mean ± std, K folds)", fontsize=11)
    fig.suptitle("PM AUPRC Degradation vs Training Noise Level", fontsize=13)
    fig.tight_layout()
    out = RESULTS_DIR / "degradation_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_matched_control(matched_rows, noise_levels, encoders):
    enc_colors = {enc: c for enc, c in zip(encoders, ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"])}

    fig, ax = plt.subplots(figsize=(9, 5))
    for enc in encoders:
        rows = [r for r in matched_rows if r["encoder"] == enc]
        if not rows:
            continue
        rows = sorted(rows, key=lambda r: r["noise_p"])
        xs = [r["noise_p"] if r["noise_p"] > 0 else 1e-4 for r in rows]
        ys = [r["delta_pm_mean"] for r in rows]
        lo = [r["delta_pm_mean"] - r["ci_lo"] for r in rows]
        hi = [r["ci_hi"] - r["delta_pm_mean"] for r in rows]
        ax.errorbar(
            xs, ys, yerr=[lo, hi],
            color=enc_colors.get(enc, "gray"),
            marker="o", capsize=3, markersize=5,
            label=enc.replace("_onnx", ""),
        )

    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("noise_p (log scale)", fontsize=11)
    ax.set_ylabel("Δ_PM (Q3 − C1 AUPRC) ± 95% CI", fontsize=11)
    ax.set_title("Matched-Control Gap vs Training Noise (Q3 vqc-claqs − C1 classical)", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = RESULTS_DIR / "matched_control_plot.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
