
from __future__ import annotations

import csv
import datetime as dt
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from src.embed import EmbeddingDataset
from src.metrics import compute_metrics

from experiment_multiple_models.onnx_encoders import ENCODERS
from experiment_multiple_models.proj_ablation.train import (
    CKPT_DIR, PARENT_CKPT, PROJ_VARIANTS, ENCODER_HEADS, RESULTS_DIR,
    _ckpt_name, _parent_ckpt_name,
)

ROOT      = Path("experiment_multiple_models")
CACHE_DIR = ROOT / "cache"
MANIFEST  = ROOT / "manifest" / "indices.json"

EVAL_CSV   = RESULTS_DIR / "proj_ablation_eval.csv"
STATS_CSV  = RESULTS_DIR / "proj_ablation_stats.csv"

BOOT = 2000
PERM = 2000
RNG  = np.random.default_rng(20260525)

EVAL_COLS = [
    "encoder", "group", "model", "proj_variant", "proj_tag", "seed",
    "split", "test_set", "n", "pos_rate",
    "auprc", "auprc_ci_lo", "auprc_ci_hi",
    "f1", "precision", "recall", "ece", "brier",
    "threshold_used", "ckpt", "git_sha", "timestamp",
]

STATS_COLS = [
    "encoder", "head", "comparison",
    "proj_variant_a", "proj_variant_b",
    "split", "n_seeds",
    "mean_a", "mean_b", "delta",
    "boot_ci_lo", "boot_ci_hi", "perm_p", "cohens_dz",
    "verdict", "git_sha", "timestamp",
]


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _load_ckpt(path: Path):
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def _find_ckpt(model_type: str, encoder: str, variant: str, seed: int) -> Path:
    if variant == "trainable":
        return _parent_ckpt_name(model_type, encoder, seed)
    proj_tag = PROJ_VARIANTS[variant]
    return CKPT_DIR / _ckpt_name(model_type, encoder, proj_tag, seed)


def _find_cache(encoder: str, prefix: str) -> Path:
    import glob
    matches = sorted(glob.glob(str(CACHE_DIR / encoder / f"{prefix}_*.pt")))
    if not matches:
        raise FileNotFoundError(f"no cache: encoder={encoder} prefix={prefix}")
    return Path(matches[-1])


def _bootstrap_ci(a: np.ndarray, b: np.ndarray, n: int = BOOT,
                  rng: np.random.Generator = RNG) -> tuple[float, float]:
    deltas = []
    for _ in range(n):
        idx = rng.integers(0, len(a), len(a))
        deltas.append(
            average_precision_score(a[idx, 0], a[idx, 1]) -
            average_precision_score(b[idx, 0], b[idx, 1])
        )
    arr = np.array(deltas)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _perm_p(a: np.ndarray, b: np.ndarray, n: int = PERM,
            rng: np.random.Generator = RNG) -> float:
    obs = (average_precision_score(a[:, 0], a[:, 1]) -
           average_precision_score(b[:, 0], b[:, 1]))
    count = 0
    for _ in range(n):
        swap = rng.random(len(a)) > 0.5
        ya = np.where(swap, b[:, 0], a[:, 0])
        pa = np.where(swap, b[:, 1], a[:, 1])
        yb = np.where(swap, a[:, 0], b[:, 0])
        pb = np.where(swap, a[:, 1], b[:, 1])
        d  = average_precision_score(ya, pa) - average_precision_score(yb, pb)
        if abs(d) >= abs(obs):
            count += 1
    return (count + 1) / (n + 1)


def _cohens_dz(vals: list[float]) -> float:
    if len(vals) < 2:
        return float("nan")
    import math
    m = sum(vals) / len(vals)
    s = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    return m / s if s > 0 else float("nan")


def _verdict(delta: float, ci_lo: float, ci_hi: float, dz: float) -> str:
    ci_pos = ci_lo > 0
    ci_neg = ci_hi < 0
    if ci_pos and abs(dz) >= 0.5:
        return "A better (CI+dz)"
    if ci_neg and abs(dz) >= 0.5:
        return "B better (CI+dz)"
    return "tied"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sha = _git_sha()
    ts  = dt.datetime.now().isoformat(timespec="seconds")

    fh_eval  = EVAL_CSV.open("w", newline="", encoding="utf-8")
    fh_stats = STATS_CSV.open("w", newline="", encoding="utf-8")
    w_eval   = csv.DictWriter(fh_eval,  fieldnames=EVAL_COLS)
    w_stats  = csv.DictWriter(fh_stats, fieldnames=STATS_COLS)
    w_eval.writeheader()
    w_stats.writeheader()

    # probs[encoder][head][variant][seed] = {"pm": (labels, probs), "nat": ...}
    probs: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    for enc_name, head_specs in ENCODER_HEADS.items():
        print(f"\n[proj_abl/eval] === {enc_name} ===")
        try:
            pm_cache  = _find_cache(enc_name, "test_pm")
            nat_cache = _find_cache(enc_name, "test_nat")
            val_cache = _find_cache(enc_name, "val")
        except FileNotFoundError as e:
            print(f"  !! {e}")
            continue

        pm_ds  = EmbeddingDataset(pm_cache)
        nat_ds = EmbeddingDataset(nat_cache)
        val_ds = EmbeddingDataset(val_cache)

        from torch.utils.data import DataLoader
        pm_loader  = DataLoader(pm_ds,  batch_size=256)
        nat_loader = DataLoader(nat_ds, batch_size=256)
        val_loader = DataLoader(val_ds, batch_size=256)

        for model_type, group in head_specs:
            for variant in PROJ_VARIANTS:
                proj_tag = PROJ_VARIANTS[variant]
                for seed in range(3):
                    ckpt_path = _find_ckpt(model_type, enc_name, variant, seed)
                    ckpt = _load_ckpt(ckpt_path)
                    if ckpt is None:
                        print(f"  [MISS] {ckpt_path.name}")
                        continue

                    from src.model_emb import EmbeddingClassifier
                    from src.train_emb import apply_proj_variant
                    d_enc = ENCODERS[enc_name].d_enc
                    model = EmbeddingClassifier(
                        bert_dim=d_enc, proj_dim=256, hidden_dim=8,
                        n_qubits=8, q_layers=8, q_depth=8,
                        model_type=model_type, n_uploads=4, n_measure=2,
                        n_chunks=1, noise_type="none", noise_p=0.0,
                    )
                    apply_proj_variant(model, variant, d_enc)
                    model.load_state_dict(ckpt["model_state_dict"])
                    model.eval()

                    thr = ckpt["val_threshold"]

                    def _infer(loader):
                        labs, pbs = [], []
                        with torch.no_grad():
                            for batch in loader:
                                logits = model(batch["embedding"])
                                pb = torch.softmax(logits, -1)[:, 1]
                                labs.extend(batch["label"].tolist())
                                pbs.extend(pb.tolist())
                        return labs, pbs

                    def _eval_split(loader, test_set: str, n_expected: int):
                        labs, pbs = _infer(loader)
                        m = compute_metrics(labs, pbs, threshold=thr, beta=0.5)
                        import math
                        ci_lo, ci_hi = float("nan"), float("nan")
                        try:
                            arr = np.array(list(zip(labs, pbs)))
                            ci_lo_v, ci_hi_v = _bootstrap_ci(arr, arr)
                            ci_lo, ci_hi = ci_lo_v, ci_hi_v
                        except Exception:
                            pass
                        pos_rate = sum(labs) / len(labs) if labs else 0.0
                        return dict(
                            encoder=enc_name, group=group, model=model_type,
                            proj_variant=variant, proj_tag=proj_tag, seed=seed,
                            split="test" if test_set in ("pm", "nat") else "val",
                            test_set=test_set if test_set in ("pm", "nat") else "",
                            n=len(labs), pos_rate=round(pos_rate, 4),
                            auprc=round(m.auprc, 6),
                            auprc_ci_lo=round(ci_lo, 6) if not math.isnan(ci_lo) else "",
                            auprc_ci_hi=round(ci_hi, 6) if not math.isnan(ci_hi) else "",
                            f1=round(m.f1, 6), precision=round(m.precision, 6),
                            recall=round(m.recall, 6),
                            ece=round(m.ece, 6), brier=round(m.brier, 6),
                            threshold_used=round(thr, 6),
                            ckpt=ckpt_path.name, git_sha=sha, timestamp=ts,
                        ), labs, pbs

                    val_row, _, _ = _eval_split(val_loader, "val", len(val_ds))
                    pm_row,  pm_labs, pm_pbs  = _eval_split(pm_loader,  "pm",  len(pm_ds))
                    nat_row, nat_labs, nat_pbs = _eval_split(nat_loader, "nat", len(nat_ds))

                    for row in (val_row, pm_row, nat_row):
                        w_eval.writerow(row)
                    fh_eval.flush()

                    probs[enc_name][model_type][variant][seed] = {
                        "pm":  np.array(list(zip(pm_labs,  pm_pbs))),
                        "nat": np.array(list(zip(nat_labs, nat_pbs))),
                    }
                    print(f"  {variant:<14} {enc_name:<24} {model_type:<22} s{seed} "
                          f"val={val_row['auprc']:.4f}  "
                          f"pm={pm_row['auprc']:.4f}  "
                          f"nat={nat_row['auprc']:.4f}")

    # -----------------------------------------------------------------------
    # Stats: Δ_proj comparisons + Δ_PM per variant
    # -----------------------------------------------------------------------
    print("\n[proj_abl/eval] computing statistics...")

    def _mean_auprc(enc, head, variant, split="pm") -> tuple[float, list[float]]:
        per_seed = probs[enc][head][variant]
        vals = []
        for seed, data in per_seed.items():
            arr = data[split]
            if arr is not None and len(arr) > 0:
                vals.append(average_precision_score(arr[:, 0], arr[:, 1]))
        return (sum(vals) / len(vals) if vals else float("nan")), vals

    for enc_name, head_specs in ENCODER_HEADS.items():
        for model_type, group in head_specs:
            # --- Δ_proj: trainable vs frozen, trainable vs random_fixed
            for split in ("pm", "nat"):
                mean_train, seed_train = _mean_auprc(enc_name, model_type, "trainable", split)
                mean_frz,   seed_frz   = _mean_auprc(enc_name, model_type, "frozen",    split)
                mean_rnd,   seed_rnd   = _mean_auprc(enc_name, model_type, "random_fixed", split)

                for (var_b, mean_b, seeds_b), comparison in [
                    (("frozen",       mean_frz, seed_frz),       "trainable_vs_frozen"),
                    (("random_fixed", mean_rnd, seed_rnd), "trainable_vs_random_fixed"),
                ]:
                    if len(seed_train) < 2 or len(seeds_b) < 2:
                        continue
                    try:
                        arr_a = np.concatenate([probs[enc_name][model_type]["trainable"][s][split]
                                                for s in probs[enc_name][model_type]["trainable"]])
                        arr_b = np.concatenate([probs[enc_name][model_type][var_b][s][split]
                                                for s in probs[enc_name][model_type][var_b]])
                        ci_lo, ci_hi = _bootstrap_ci(arr_a, arr_b)
                        p_val = _perm_p(arr_a, arr_b)
                    except Exception:
                        ci_lo = ci_hi = p_val = float("nan")

                    delta = mean_train - mean_b
                    dz = _cohens_dz([a - b for a, b in zip(seed_train, seeds_b)])
                    import math
                    verdict = _verdict(delta, ci_lo, ci_hi, dz) if not math.isnan(ci_lo) else "insufficient data"

                    w_stats.writerow({
                        "encoder": enc_name, "head": model_type,
                        "comparison": comparison,
                        "proj_variant_a": "trainable", "proj_variant_b": var_b,
                        "split": split, "n_seeds": len(seed_train),
                        "mean_a": round(mean_train, 6), "mean_b": round(mean_b, 6),
                        "delta": round(delta, 6),
                        "boot_ci_lo": round(ci_lo, 6) if not math.isnan(ci_lo) else "",
                        "boot_ci_hi": round(ci_hi, 6) if not math.isnan(ci_hi) else "",
                        "perm_p": round(p_val, 6) if not math.isnan(p_val) else "",
                        "cohens_dz": round(dz, 4) if not math.isnan(dz) else "",
                        "verdict": verdict, "git_sha": sha, "timestamp": ts,
                    })

            # --- Δ_PM per variant: Q3 vs C1 at each projection level
            if model_type == "vqc-claqs":
                for variant in PROJ_VARIANTS:
                    for split in ("pm", "nat"):
                        mean_q3, seeds_q3 = _mean_auprc(enc_name, "vqc-claqs",          variant, split)
                        mean_c1, seeds_c1 = _mean_auprc(enc_name, "vqc-claqs-classical", variant, split)
                        if len(seeds_q3) < 2 or len(seeds_c1) < 2:
                            continue
                        try:
                            arr_q3 = np.concatenate([probs[enc_name]["vqc-claqs"][variant][s][split]
                                                     for s in probs[enc_name]["vqc-claqs"][variant]])
                            arr_c1 = np.concatenate([probs[enc_name]["vqc-claqs-classical"][variant][s][split]
                                                     for s in probs[enc_name]["vqc-claqs-classical"][variant]])
                            ci_lo, ci_hi = _bootstrap_ci(arr_q3, arr_c1)
                            p_val = _perm_p(arr_q3, arr_c1)
                        except Exception:
                            ci_lo = ci_hi = p_val = float("nan")

                        delta = mean_q3 - mean_c1
                        dz = _cohens_dz([a - b for a, b in zip(seeds_q3, seeds_c1)])
                        import math
                        verdict = _verdict(delta, ci_lo, ci_hi, dz) if not math.isnan(ci_lo) else "insufficient data"

                        w_stats.writerow({
                            "encoder": enc_name, "head": "Q3_vs_C1",
                            "comparison": f"matched_control_{variant}",
                            "proj_variant_a": variant, "proj_variant_b": "C1",
                            "split": split, "n_seeds": len(seeds_q3),
                            "mean_a": round(mean_q3, 6), "mean_b": round(mean_c1, 6),
                            "delta": round(delta, 6),
                            "boot_ci_lo": round(ci_lo, 6) if not math.isnan(ci_lo) else "",
                            "boot_ci_hi": round(ci_hi, 6) if not math.isnan(ci_hi) else "",
                            "perm_p": round(p_val, 6) if not math.isnan(p_val) else "",
                            "cohens_dz": round(dz, 4) if not math.isnan(dz) else "",
                            "verdict": verdict, "git_sha": sha, "timestamp": ts,
                        })

        fh_stats.flush()

    fh_eval.close()
    fh_stats.close()
    print(f"\n[proj_abl/eval] EVAL  -> {EVAL_CSV}")
    print(f"[proj_abl/eval] STATS -> {STATS_CSV}")


if __name__ == "__main__":
    main()
