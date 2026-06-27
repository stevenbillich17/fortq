from __future__ import annotations
import pathlib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

HERE = pathlib.Path(__file__).resolve().parent
CLOUD = HERE.parent
PG = CLOUD / "experiments" / "experiment_projection_granularity" / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 8.6,
    "legend.frameon": False,
})
QB, CC = "#1f77b4", "#d62728"
ENC = {"distilbert": "DistilBERT", "gte_small_onnx": "GTE-small",
       "bge_small_en_v15_onnx": "BGE-small", "e5_small_v2_onnx": "E5-small",
       "all_minilm_l6_v2": "MiniLM"}
ENC_ORDER = ["distilbert", "gte_small_onnx", "bge_small_en_v15_onnx",
             "e5_small_v2_onnx", "all_minilm_l6_v2"]
CFG_ORDER = ["3q8c", "4q4c", "5q2c", "6q1c"]      # by qubit count (3->6)
BONF = 0.0025


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {name}.pdf / .png")


def _color(r):
    if r.boot_ci_lo > 0 and r.cohens_dz >= 0.5:
        return QB
    if r.boot_ci_hi < 0 and abs(r.cohens_dz) >= 0.5:
        return CC
    return "0.35"


def _ordered(df, split):
    """Rows in fixed top->bottom display order (encoder block, then granularity)."""
    sub = df[df.split == split].set_index(["encoder", "config"])
    rows = []
    for enc in ENC_ORDER:
        for cfg in CFG_ORDER:
            if (enc, cfg) in sub.index:
                rows.append((enc, cfg, sub.loc[(enc, cfg)]))
    return rows


def _panel(ax, rows, title, show_ylabels, xlim):
    n = len(rows)
    for i, (enc, cfg, r) in enumerate(rows):
        yi = n - 1 - i                                     # first row at top
        col = _color(r)
        ax.plot([r.boot_ci_lo, r.boot_ci_hi], [yi, yi], color=col, lw=2.4,
                solid_capstyle="round")
        ax.plot(r.delta_auprc, yi, "o", color=col, ms=6)
        ax.annotate(f"$\\Delta$={r.delta_auprc:+.4f}, p={r.perm_p_two_sided:.3f}",
                    xy=(0.985, yi), xycoords=("axes fraction", "data"),
                    ha="right", va="center", fontsize=7.0, color="0.4")
    # faint alternating band per encoder block (4 rows each)
    for b, enc in enumerate(ENC_ORDER):
        if b % 2 == 0:
            top = n - 1 - 4 * b + 0.5
            ax.axhspan(top - 4, top, color="0.92", zorder=0)
    ax.axvline(0, color="0.5", ls="--", lw=1)
    ax.set_yticks(range(n))
    if show_ylabels:
        labels = [f"{ENC[e]} · {c}" for (e, c, _) in rows][::-1]
        ax.set_yticklabels(labels)
    else:
        ax.tick_params(labelleft=False)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5, prune="both"))
    ax.set_title(title, fontsize=10.5)


def _xlim(rows, left=0.10, right=0.60):
    lo = min(r.boot_ci_lo for _, _, r in rows)
    hi = max(r.boot_ci_hi for _, _, r in rows)
    span = max(hi - lo, 1e-6)
    return (lo - left * span, hi + right * span)


def forest():
    df = pd.read_csv(PG / "projection_granularity_matched_control.csv")
    cv = _ordered(df, "cv24")
    nat = _ordered(df, "nat")
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.0, 0.40 * len(cv) + 1.9),
                                   sharey=True, gridspec_kw={"wspace": 0.10})
    _panel(axL, cv, "24% prevalence (held-out via nested CV) — primary",
           show_ylabels=True, xlim=_xlim(cv))
    _panel(axR, nat, "NAT 5.9% (natural prevalence, held-out) — secondary",
           show_ylabels=False, xlim=_xlim(nat))
    axL.set_xlabel(r"$\Delta$AUPRC  (VQC-CLAQS $-$ matched control)")
    axR.set_xlabel(r"$\Delta$AUPRC  (VQC-CLAQS $-$ matched control)")
    # legend (color key)
    handles = [plt.Line2D([], [], color=QB, lw=2.4, marker="o", ms=6,
                          label="quantum-favouring near-miss (CI$>$0, $d_z\\geq$0.5)"),
               plt.Line2D([], [], color=CC, lw=2.4, marker="o", ms=6,
                          label="control-favouring (CI$<$0, $|d_z|\\geq$0.5)"),
               plt.Line2D([], [], color="0.35", lw=2.4, marker="o", ms=6,
                          label="tie")]
    axL.legend(handles=handles, loc="lower left", fontsize=7.8)
    fig.suptitle("Small fixed projection (width 64), swept qubit/chunk granularity: "
                 f"0/20 cells clear Bonferroni ($\\alpha={BONF}$)",
                 y=1.005, fontsize=12)
    save(fig, "projection_granularity_forest")


if __name__ == "__main__":
    print(f"reading: {PG}")
    forest()
    print("done.")
