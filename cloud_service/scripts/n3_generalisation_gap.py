from __future__ import annotations

import csv
import math
import re
import statistics as st
from pathlib import Path

CSV_IN  = Path("noisy_results/csv/exp1_training_noise_sweep.csv")
CSV_OUT = Path("noisy_results/csv/n3_generalisation_gap.csv")
LOGS = [
    "noisy_results/exp1_run.log",
    "noisy_results/exp1_run_resume.log",
    "noisy_results/exp1_run_p5e-3_s0.log",
    "noisy_results/exp1_run_breakdown.log",
]

BANNER_RE = re.compile(r"TRAIN\s+p=([0-9.eE\-+]+)\s+seed=(\d+)")
EP_RE = re.compile(
    r"Ep (\d+)/(\d+) \| train loss=([0-9.]+) f1=([0-9.]+) \| "
    r"val loss=([0-9.]+) p=[0-9.]+ r=[0-9.]+ f1=([0-9.]+) auprc=([0-9.]+)"
)


def parse_log_blocks(path: Path):
    """Yield dicts: one per TRAIN block, with the best (max val_auprc) epoch."""
    if not path.exists():
        return
    text = path.open(encoding="utf-8", errors="replace").read()
    parts = re.split(r"(\[run_exp1\] ===== TRAIN .*? =====)", text)
    for i in range(1, len(parts), 2):
        banner = parts[i]
        body = parts[i + 1] if i + 1 < len(parts) else ""
        mb = BANNER_RE.search(banner)
        if not mb:
            continue
        p = float(mb.group(1))
        seed = int(mb.group(2))
        best = None
        for ep in EP_RE.finditer(body):
            ep_num   = int(ep.group(1))
            tr_loss  = float(ep.group(3))
            tr_f1    = float(ep.group(4))
            va_loss  = float(ep.group(5))
            va_f1    = float(ep.group(6))
            va_auprc = float(ep.group(7))
            if best is None or va_auprc > best["val_auprc"]:
                best = dict(epoch=ep_num, train_loss=tr_loss, train_f1=tr_f1,
                            val_loss=va_loss, val_f1=va_f1, val_auprc=va_auprc)
        if best is not None:
            best.update(noise_param=p, seed=seed, src=path.name)
            yield best


def main() -> None:
    # --- authoritative (p, seed) -> CSV val_auprc, p>0 only ---
    csv_auprc: dict[tuple[float, int], float] = {}
    with CSV_IN.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = float(row["noise_param"])
            if p <= 0:
                continue
            csv_auprc[(p, int(row["seed"]))] = float(row["val_auprc"])

    # --- collect every candidate block from every log ---
    candidates: dict[tuple[float, int], list[dict]] = {}
    for lg in LOGS:
        for blk in parse_log_blocks(Path(lg)):
            candidates.setdefault((blk["noise_param"], blk["seed"]), []).append(blk)

    matched: list[dict] = []
    unmatched: list[tuple[float, int]] = []
    for key, target in sorted(csv_auprc.items()):
        cands = candidates.get(key, [])
        best_blk, best_diff = None, 1e9
        for c in cands:
            d = abs(c["val_auprc"] - target)
            if d < best_diff:
                best_blk, best_diff = c, d
        if best_blk is None or best_diff > 1e-3:
            unmatched.append(key)
            continue
        row = dict(best_blk)
        row["csv_val_auprc"]  = target
        row["match_abs_diff"] = round(best_diff, 6)
        row["loss_gap"]       = round(row["val_loss"] - row["train_loss"], 6)
        row["f1_gap"]         = round(row["train_f1"] - row["val_f1"], 6)
        matched.append(row)

    cols = ["noise_param", "seed", "src", "epoch", "train_loss", "val_loss",
            "loss_gap", "train_f1", "val_f1", "f1_gap",
            "val_auprc", "csv_val_auprc", "match_abs_diff"]
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(matched, key=lambda x: (x["noise_param"], x["seed"])):
            w.writerow({k: r[k] for k in cols})

    print(f"matched {len(matched)}/{len(csv_auprc)} trained (p>0, seed) rows "
          f"from logs (tol<1e-3)")
    if unmatched:
        print(f"UNMATCHED (no log trajectory found): {unmatched}")

    # --- aggregate by noise level ---
    levels = sorted({r["noise_param"] for r in matched})
    print(f"\n{'p':>8} {'n':>2} {'loss_gap mean±std':>22} "
          f"{'f1_gap mean±std':>22} {'val_auprc':>10}")
    agg = []
    for p in levels:
        rs = [r for r in matched if r["noise_param"] == p]
        lg = [r["loss_gap"] for r in rs]
        fg = [r["f1_gap"] for r in rs]
        va = [r["val_auprc"] for r in rs]
        lg_m, fg_m = st.mean(lg), st.mean(fg)
        lg_s = st.stdev(lg) if len(lg) > 1 else 0.0
        fg_s = st.stdev(fg) if len(fg) > 1 else 0.0
        agg.append((p, lg_m, fg_m))
        print(f"{p:>8} {len(rs):>2} {lg_m:>9.4f} ± {lg_s:<8.4f} "
              f"{fg_m:>9.4f} ± {fg_s:<8.4f} {st.mean(va):>10.4f}")

    # --- trend tests: does the gap shrink as p grows? ---
    def spearman(xs, ys):
        def rank(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            r = [0.0] * len(v)
            for pos, idx in enumerate(order):
                r[idx] = pos + 1
            return r
        rx, ry = rank(xs), rank(ys)
        n = len(xs)
        d2 = sum((a - b) ** 2 for a, b in zip(rx, ry))
        return 1 - 6 * d2 / (n * (n * n - 1))

    def ols_slope(xs, ys):
        mx, my = st.mean(xs), st.mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        return sxy / sxx if sxx else float("nan")

    ps      = [a[0] for a in agg]
    logps   = [math.log10(p) for p in ps]
    lg_mean = [a[1] for a in agg]
    fg_mean = [a[2] for a in agg]

    # Two-tailed α=0.05 critical |Spearman rho| for n aggregated noise levels.
    # n=7 -> ~0.786 (standard rho critical-value table).
    n_levels = len(agg)
    RHO_CRIT = {5: 0.900, 6: 0.829, 7: 0.786, 8: 0.738}.get(n_levels, 0.0)

    print("\n=== Noise-as-regularisation (B9) trend test ===")
    print("Hypothesis: implicit regularisation -> gap DECREASES as p grows "
          "(negative Spearman/slope), the effect exceeds seed noise, and BOTH")
    print("gap measures agree.")
    results = {}
    for name, ys, raw in (("loss_gap", lg_mean, [r["loss_gap"] for r in matched]),
                          ("f1_gap",   fg_mean, [r["f1_gap"]   for r in matched])):
        rho   = spearman(ps, ys)
        slope = ols_slope(logps, ys)
        sig   = abs(rho) >= RHO_CRIT
        eff   = max(ys) - min(ys)                       # range of mean gap
        seed_noise = st.mean([st.stdev([r[name] for r in matched
                                        if r["noise_param"] == p]) for p in ps])
        results[name] = dict(rho=rho, slope=slope, sig=sig,
                             eff=eff, seed_noise=seed_noise)
        print(f"  {name:<9}: Spearman={rho:+.3f} "
              f"(|rho|{'>=' if sig else '<'}{RHO_CRIT:.3f} crit, n={n_levels} "
              f"-> {'significant' if sig else 'NOT significant'})  "
              f"slope/decade={slope:+.4f}  "
              f"effect(range={eff:.4f}) vs seed-noise(~{seed_noise:.4f})")

    lg_r, fg_r = results["loss_gap"], results["f1_gap"]
    both_neg   = lg_r["rho"] < 0 and fg_r["rho"] < 0
    any_sig    = lg_r["sig"] or fg_r["sig"]
    eff_real   = (lg_r["eff"] > lg_r["seed_noise"]) or (fg_r["eff"] > fg_r["seed_noise"])
    if both_neg and any_sig and eff_real:
        overall = "SUPPORTS noise-as-regularisation"
    else:
        overall = ("NEGATIVE: no robust noise-as-regularisation effect "
                   "(measures disagree and/or not significant and/or effect "
                   "< seed noise)")
    print(f"\n  OVERALL VERDICT: {overall}")

    print(f"\nCSV: {CSV_OUT}")


if __name__ == "__main__":
    main()
