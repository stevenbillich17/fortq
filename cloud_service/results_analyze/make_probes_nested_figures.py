from __future__ import annotations
import pathlib
import traceback
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE.parent / "experiments" / "experiment_probes_nested" / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 8.6,
    "legend.frameon": False,
})
QB, CC, BL, GD, NATC = "#1f77b4", "#d62728", "#7f7f7f", "#2ca02c", "#9ecae1"


def rd(name):
    return pd.read_csv(RESULTS / name)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {name}.pdf / .png")


def depth_nested():
    d = rd("depth_nested_matched_control.csv")
    g = rd("depth_nested_grad_stats.csv")
    gq = g[g.model == "qnn"].groupby("q_depth")["grad_var"].mean()

    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6), constrained_layout=True)
    for split, col, fmt, lab in (("cv24", QB, "o-", "24% held-out (primary)"),
                                 ("nat", "#5a7fb0", "s--", "NAT (secondary)")):
        s = d[d.split == split].sort_values("q_depth")
        ax[0].errorbar(s.q_depth, s.delta_auprc,
                       yerr=[s.delta_auprc - s.boot_ci_lo, s.boot_ci_hi - s.delta_auprc],
                       fmt=fmt, color=col, capsize=4, ms=6, lw=1.6, label=lab)
    ax[0].axhline(0, color=BL, lw=1, ls="--")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(sorted(d.q_depth.unique()))
    ax[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[0].set_xlabel(r"circuit depth $L$ (layers)")
    ax[0].set_ylabel(r"$\Delta$ AUPRC (QNN $-$ control)", labelpad=6)
    ax[0].legend(loc="best")
    ax[0].grid(alpha=.25)

    ax[1].plot(gq.index, gq.values, "o-", color=QB, ms=6, lw=1.6)
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xticks(sorted(gq.index))
    ax[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[1].set_xlabel(r"circuit depth $L$ (layers)")
    ax[1].set_ylabel(r"mean grad. variance $\mathrm{Var}[\partial_\theta]$", labelpad=6)
    ax[1].set_ylim(1e-4, 1e-2)        # wide range: a barren plateau would decay orders of magnitude
    ax[1].grid(alpha=.25, which="both")
    fig.align_ylabels(ax)
    save(fig, "depth_study_nested")
    cv = d[d.split == "cv24"].sort_values("q_depth")
    print("    depth cv24 gap:", dict(zip(cv.q_depth, cv.delta_auprc.round(4))))
    print("    grad var:", {k: f"{v:.2e}" for k, v in gq.items()})


def entanglement_nested():
    e = rd("entanglement_nested_matched_control.csv")
    e = e.set_index("split").loc[["cv24", "nat"]].reset_index()
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    x = np.arange(len(e))
    ax.bar(x, e.delta_auprc, width=0.5, color=[GD, NATC],
           yerr=[e.delta_auprc - e.boot_ci_lo, e.boot_ci_hi - e.delta_auprc],
           capsize=6, edgecolor="black", lw=0.6)
    ax.axhline(0, color=BL, lw=1, ls="--")
    hi = float(e.boot_ci_hi.max())
    ax.set_ylim(float(e.boot_ci_lo.min()) - 0.006, hi + 0.022)
    for xi, r in zip(x, e.itertuples()):
        ax.annotate(f"$\\Delta$={r.delta_auprc:+.4f}\np={r.perm_p_two_sided:.3f}",
                    (xi, r.boot_ci_hi), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color="0.35")
    ax.set_xticks(x)
    ax.set_xticklabels(["24% held-out\n(primary)", "NAT\n(secondary)"])
    ax.set_ylabel(r"$\Delta$ AUPRC (entangled $-$ product)")
    ax.set_title("Removing the entangling ring (CNOTs): tied at $n{=}15$ on the fair held-out",
                 fontsize=10, pad=22)
    ax.grid(axis="y", alpha=.25)
    save(fig, "entanglement_ablation_nested")
    print("    entanglement gaps:", dict(zip(e.split, e.delta_auprc.round(4))))


def main():
    print(f"Reading CSVs from: {RESULTS}")
    ok = 0
    for f in (depth_nested, entanglement_nested):
        try:
            f(); ok += 1
        except Exception as e:
            print(f"  [SKIP] {f.__name__}: {e}"); traceback.print_exc()
    print(f"\nDone: {ok}/2 figures.")


if __name__ == "__main__":
    main()
