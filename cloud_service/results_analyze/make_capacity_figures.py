from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
CLOUD = HERE.parent
DE = CLOUD / "experiments" / "experiment_data_efficiency" / "results"
EX = CLOUD / "experiments" / "experiment_expressibility" / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 8.6,
    "legend.frameon": False,
})
ENC = {"all_minilm_l6_v2": "MiniLM", "distilbert": "DistilBERT",
       "gte_small_onnx": "GTE-small", "bge_small_en_v15_onnx": "BGE-small",
       "e5_small_v2_onnx": "E5-small"}
ECOL = {"distilbert": "#1f77b4", "gte_small_onnx": "#d62728",
        "bge_small_en_v15_onnx": "#2ca02c", "e5_small_v2_onnx": "#9467bd"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {name}.pdf / .png")


def data_efficiency():
    df = pd.read_csv(DE / "data_efficiency_matched_control.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
    titles = {"cv24": "24% held-out (nested cv, primary)",
              "nat": "NAT held-out (natural ~5-7% prevalence)"}
    for ax, split in zip(axes, ("cv24", "nat")):
        sub = df[df["split"] == split]
        for enc in [e for e in ENC if e in sub["encoder"].unique()]:
            s = sub[sub["encoder"] == enc].sort_values("m")
            c = ECOL.get(enc, "#7f7f7f")
            ax.plot(s["m"], s["delta_auprc"], "-o", color=c, ms=4,
                    label=ENC[enc], lw=1.6)
            ax.fill_between(s["m"], s["boot_ci_lo"], s["boot_ci_hi"],
                            color=c, alpha=0.12)
        ax.axhline(0.0, color="0.4", lw=1.0, ls="--")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(sub["m"].unique()))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("training-set size $m$ (log scale)")
        ax.set_title(titles[split])
    axes[0].set_ylabel(r"$\Delta$AUPRC  (circuit $-$ matched control)")
    axes[0].legend(title="encoder", loc="best")
    fig.suptitle("Data-efficiency: circuit vs matched control as training data shrinks",
                 y=1.02, fontsize=12)
    save(fig, "data_efficiency")


def expressibility():
    df = pd.read_csv(EX / "expressibility.csv")
    names = {"effsu2": "EfficientSU2 (QNN / CLAQS)", "sel": "StronglyEntangling (VQC-Amp)"}
    col = {"effsu2": "#1f77b4", "sel": "#d62728"}
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2))
    for a in df["ansatz"].unique():
        s = df[df["ansatz"] == a].sort_values("depth")
        axL.plot(s["depth"], s["expr_kl"], "-o", color=col[a], ms=5, label=names[a])
        axR.plot(s["depth"], s["mw_entangled"], "-o", color=col[a], ms=5, label=names[a])
    axL.set_yscale("log")
    axL.set_xscale("log", base=2)
    axL.set_xticks(sorted(df["depth"].unique()))
    axL.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axL.set_xlabel("circuit depth $L$")
    axL.set_ylabel("expressibility: KL from Haar  (lower = more expressive)")
    axL.set_title("Expressibility vs depth")
    axL.legend(loc="best")
    axR.axhline(0.0, color="0.6", lw=1.0, ls=":")
    axR.set_xscale("log", base=2)
    axR.set_xticks(sorted(df["depth"].unique()))
    axR.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axR.set_ylim(-0.04, 1.04)
    axR.set_xlabel("circuit depth $L$")
    axR.set_ylabel("Meyer$-$Wallach $Q$  (0 = product, 1 = max)")
    axR.set_title("Entangling capability vs depth")
    axR.annotate("CNOTs removed (product): $Q=0$ at every depth",
                 xy=(2, 0.03), fontsize=8.4, color="0.4")
    save(fig, "expressibility")


if __name__ == "__main__":
    try:
        data_efficiency()
    except FileNotFoundError as e:
        print(f"  [skip data_efficiency] {e}")
    expressibility()
