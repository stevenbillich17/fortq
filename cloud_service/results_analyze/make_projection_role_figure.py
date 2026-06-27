from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
CLOUD = HERE.parent
PR = CLOUD / "experiments" / "experiment_projection_role" / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12.5, "axes.labelsize": 11.5, "legend.fontsize": 10,
    "legend.frameon": False,
})
QCOL, CCOL = "#1f77b4", "#d62728"
REGIME_ORDER = ["learned256", "noproj", "frozen256"]
REGIME_LABEL = {
    "learned256": "learned\n$\\mathrm{Linear}(768{\\to}256)$\n~197k params",
    "noproj":     "no projection\nfixed $768{\\to}3{\\times}256$\n0 params",
    "frozen256":  "frozen random\n$\\mathrm{Linear}(768{\\to}256)$\nJohnson–Lindenstrauss",
}
SPLIT = "cv24"
BASELINE = 0.242


def arm_stats(split):
    df = pd.read_csv(PR / "projection_role_runs.csv")
    s = df[df.split == split]
    g = s.groupby(["regime", "model"])["auprc"]
    return g.mean(), g.std(ddof=0)


def deltas(split):
    df = pd.read_csv(PR / "projection_role_matched_control.csv")
    d = df[df.split == split].set_index("regime")
    return d


def main():
    mean, std = arm_stats(SPLIT)
    mc = deltas(SPLIT)
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    x = np.arange(len(REGIME_ORDER))
    bw = 0.38

    def get(reg, model, table):
        try:
            return table.loc[(reg, model)]
        except KeyError:
            return np.nan

    q_m = [get(r, "vqc-claqs", mean) for r in REGIME_ORDER]
    q_s = [get(r, "vqc-claqs", std) for r in REGIME_ORDER]
    c_m = [get(r, "vqc-claqs-classical", mean) for r in REGIME_ORDER]
    c_s = [get(r, "vqc-claqs-classical", std) for r in REGIME_ORDER]

    ax.bar(x - bw / 2, q_m, bw, yerr=q_s, capsize=3, color=QCOL,
           edgecolor="white", label="quantum (VQC-CLAQS)",
           error_kw=dict(lw=1.0, alpha=0.5))
    ax.bar(x + bw / 2, c_m, bw, yerr=c_s, capsize=3, color=CCOL,
           edgecolor="white", label="matched control (Linear)",
           error_kw=dict(lw=1.0, alpha=0.5))

    for xi, (qm, cm) in zip(x, zip(q_m, c_m)):
        for xx, mm in ((xi - bw / 2, qm), (xi + bw / 2, cm)):
            if not np.isnan(mm):
                ax.annotate(f"{mm:.3f}", (xx, mm), xytext=(0, 2),
                            textcoords="offset points", ha="center",
                            va="bottom", fontsize=8.0, color="0.3")

    # paired delta + p above each regime
    top = np.nanmax([np.nanmax(q_m), np.nanmax(c_m)])
    for xi, reg in zip(x, REGIME_ORDER):
        if reg not in mc.index:
            continue
        row = mc.loc[reg]
        d, p = float(row["delta_auprc"]), float(row["perm_p_two_sided"])
        verd = str(row.get("verdict", ""))
        ax.annotate(f"$\\Delta$={d:+.3f}\np={p:.3f}", (xi, top + 0.07),
                    ha="center", va="bottom", fontsize=8.6, color="0.25")

    ax.axhline(BASELINE, color="0.45", ls="--", lw=1.1)
    ax.annotate(f"random baseline (24% prevalence, AUPRC$\\approx${BASELINE:g})",
                xy=(len(REGIME_ORDER) - 0.5, BASELINE), xytext=(0, 3),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=8.5, color="0.45")

    ax.set_xticks(x)
    ax.set_xticklabels([REGIME_LABEL[r] for r in REGIME_ORDER], fontsize=9.2)
    ax.set_ylim(0, min(1.0, top + 0.22))
    ax.set_ylabel("AUPRC")

    #ax.set_ylabel("AUPRC  (24% held-out, nested CV, $n{=}15$)")
    #ax.set_title("Where does the signal live? Removing the learned projection (DistilBERT, 8 qubits)")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14))
    fig.subplots_adjust(bottom=0.26)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"projection_role.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("  [fig] projection_role.pdf / .png")


if __name__ == "__main__":
    main()
