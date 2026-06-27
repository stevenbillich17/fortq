from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
CLOUD = HERE.parent
PG = CLOUD / "experiments" / "experiment_projection_granularity" / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.labelsize": 11.5, "legend.fontsize": 9.5,
    "legend.frameon": False,
})
ENC = {"distilbert": "DistilBERT", "gte_small_onnx": "GTE-small",
       "bge_small_en_v15_onnx": "BGE-small", "e5_small_v2_onnx": "E5-small",
       "all_minilm_l6_v2": "MiniLM"}
ENC_ORDER = ["distilbert", "gte_small_onnx", "bge_small_en_v15_onnx",
             "e5_small_v2_onnx", "all_minilm_l6_v2"]
# config -> (label for legend, colour)
CFG = {
    "3q8c": ("3 qubits x 8 chunks", "#4C72B0"),
    "4q4c": ("4 qubits x 4 chunks", "#55A868"),
    "5q2c": ("5 qubits x 2 chunks", "#DD8452"),
    "6q1c": ("6 qubits x 1 chunk",  "#8172B3"),
}
CFG_ORDER = ["3q8c", "4q4c", "5q2c", "6q1c"]
SPLIT = "cv24"
BASELINE = 0.242           # 24% positive prevalence -> random-classifier AUPRC


def quantum_stats(split):
    df = pd.read_csv(PG / "projection_granularity_runs.csv")
    q = df[(df.model == "vqc-claqs") & (df.split == split)]
    g = q.groupby(["encoder", "config"])["auprc"]
    return g.mean(), g.std(ddof=0)


def main():
    mean, std = quantum_stats(SPLIT)
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    n_cfg = len(CFG_ORDER)
    bw = 0.80 / n_cfg
    x = np.arange(len(ENC_ORDER))

    for j, cfg in enumerate(CFG_ORDER):
        label, col = CFG[cfg]
        ms = [mean.get((e, cfg), np.nan) for e in ENC_ORDER]
        ss = [std.get((e, cfg), 0.0) for e in ENC_ORDER]
        xc = x + (j - (n_cfg - 1) / 2) * bw
        bars = ax.bar(xc, ms, bw * 0.96, yerr=ss, capsize=2.5, color=col,
                      edgecolor="white", linewidth=0.5, label=label,
                      error_kw=dict(lw=1.0, alpha=0.55))
        for xi, m in zip(xc, ms):
            if not np.isnan(m):
                ax.annotate(f"{m:.2f}", (xi, m), xytext=(0, 2),
                            textcoords="offset points", ha="center",
                            va="bottom", fontsize=7.0, color="0.30")

    ax.axhline(BASELINE, color="0.45", ls="--", lw=1.1)
    ax.annotate(f"random baseline (24% prevalence, AUPRC$\\approx${BASELINE:g})",
                xy=(len(ENC_ORDER) - 0.5, BASELINE), xytext=(0, 3),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=8.5, color="0.45")

    ax.set_xticks(x)
    ax.set_xticklabels([ENC[e] for e in ENC_ORDER])
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("AUPRC  (24% held-out, nested CV, $n{=}15$)")
    ax.set_title("Quantum circuit (VQC-CLAQS) performance at a small projection (width 64)")
    ax.legend(title="qubit / chunk split", ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.10))
    fig.subplots_adjust(bottom=0.22)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"projection_granularity_quantum.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("  [fig] projection_granularity_quantum.pdf / .png")


if __name__ == "__main__":
    main()
