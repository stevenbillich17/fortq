from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

HERE = pathlib.Path(__file__).resolve().parent
CLOUD = HERE.parent
REPO = CLOUD.parent
STRONGER = CLOUD / "experiment_stronger_old" / "results"
ZOO_BIASED = REPO / "experiment_multiple_models" / "results" / "matched_control_stats.csv"
# nested re-run: cv_val is scored on the untouched outer fold, so the 24% delta is
# an UNBIASED held-out estimate (vs the non-nested cv_val, which is the selection slice).
ZOO_CVVAL = STRONGER / "zoo_vqcclaqs_nested_n15_cvval_matched_control.csv"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 8.6,
    "legend.frameon": False,
})
QB, CC, BL, GD = "#1f77b4", "#d62728", "#7f7f7f", "#2ca02c"
ENC = {"all_minilm_l6_v2": "MiniLM", "distilbert": "DistilBERT", "gte_small_onnx": "GTE-small",
       "mobilebert_onnx": "MobileBERT", "tinybert": "TinyBERT", "bge_small_en_v15_onnx": "BGE-small",
       "e5_small_v2_onnx": "E5-small", "jina_v5_nano_class_onnx": "Jina"}
DROP = {"mobilebert_onnx"}   # frozen-extractor collapse (q==c==0.446); excluded, noted in caption


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {name}.pdf / .png")


def _auto_xlim(s, left_frac=0.10, right_frac=0.62):
    """x-limits from the CI extent, leaving a wide right margin for the
    right-aligned Delta/p text column. Symmetric data -> symmetric-ish view."""
    lo = float(s.boot_ci_lo.min())
    hi = float(s.boot_ci_hi.max())
    span = max(hi - lo, 1e-6)
    return (lo - left_frac * span, hi + right_frac * span)


def _forest_panel(ax, s, title, show_ylabels, xlim):
    """One forest panel: a paired-delta CI line + dot + p-annotation per encoder.
    Blue = quantum-favouring near-miss (CI>0, dz>=0.5), red = control-favouring,
    grey = tie. Rows must already be ordered top-to-bottom."""
    for yi in range(len(s)):
        r = s.iloc[yi]
        lo, hi, d, p, dz = (r.boot_ci_lo, r.boot_ci_hi, r.delta_auprc,
                            r.perm_p_two_sided, r.cohens_dz)
        if lo > 0 and dz >= 0.5:
            col = QB
        elif hi < 0 and abs(dz) >= 0.5:
            col = CC
        else:
            col = "0.35"
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.4, solid_capstyle="round")
        ax.plot(d, yi, "o", color=col, ms=6)
        # right-aligned numeric column inside the panel (never clipped / never
        # collides with the neighbouring panel)
        ax.annotate(f"$\\Delta$={d:+.4f}, p={p:.3f}",
                    xy=(0.985, yi), xycoords=("axes fraction", "data"),
                    ha="right", va="center", fontsize=7.2, color="0.4")
    ax.axvline(0, color="0.5", ls="--", lw=1)
    ax.set_yticks(range(len(s)))
    if show_ylabels:
        ax.set_yticklabels([ENC.get(e, e) for e in s.encoder])
    else:
        ax.tick_params(labelleft=False)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5, prune="both"))
    ax.margins(y=0.08)
    ax.set_title(title, fontsize=10.5)


def zoo_forest_n15():
    """Two-panel zoo: PRIMARY 24% held-out (nested CV, unbiased) + SECONDARY NAT.
    The 44% PM split is dropped from primary reporting."""
    df = pd.read_csv(ZOO_CVVAL)
    cv = df[(df.split == "cv_val") & (~df.encoder.isin(DROP))].copy().sort_values("delta_auprc")
    order = list(cv.encoder)                                   # share the row order
    nat = df[df.split == "nat"].set_index("encoder").loc[order].reset_index()

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.6, 0.52 * len(cv) + 1.7),
                                   sharey=True, gridspec_kw={"wspace": 0.12})
    _forest_panel(axL, cv, "24% prevalence (held-out via nested CV) — primary",
                  show_ylabels=True, xlim=_auto_xlim(cv))
    _forest_panel(axR, nat, "NAT 5.9% (natural prevalence, held-out) — secondary",
                  show_ylabels=False, xlim=_auto_xlim(nat))
    axL.set_xlabel(r"$\Delta$AUPRC  (VQC-CLAQS $-$ matched control)")
    axR.set_xlabel(r"$\Delta$AUPRC  (VQC-CLAQS $-$ matched control)")
    save(fig, "zoo_forest_n15")
    for split, sub in (("24% cv_val", cv), ("NAT", nat)):
        print(f"  -- {split} --")
        for _, r in sub.iterrows():
            print(f"   {ENC.get(r.encoder, r.encoder):11s} d={r.delta_auprc:+.4f} "
                  f"CI[{r.boot_ci_lo:+.4f},{r.boot_ci_hi:+.4f}] p={r.perm_p_two_sided:.3f} "
                  f"dz={r.cohens_dz:+.2f} {r.equivalence}")


def gte_collapse_n15():
    """GTE-small: original biased protocol (fixed 44% val, 3 seeds) vs the fair
    nested KFold (24% held-out, n=15). The near-miss collapses under fair eval."""
    new = pd.read_csv(ZOO_CVVAL)
    k = new[(new.encoder == "gte_small_onnx") & (new.split == "cv_val")].iloc[0]
    # biased value from the original zoo stats (fixed 44% val selection, 3 seeds)
    try:
        ob = pd.read_csv(ZOO_BIASED)
        o = ob[(ob.encoder == "gte_small_onnx") & (ob.quantum_head == "vqc-claqs")
               & (ob.split == "pm")].iloc[0]
        o_d, o_lo, o_hi, o_p = o.delta_auprc, o.boot_ci_lo, o.boot_ci_hi, o.perm_p_two_sided
    except Exception:
        o_d, o_lo, o_hi, o_p = 0.0081, 0.0032, 0.0133, 0.009   # reported fallback
    rows = [("original protocol\n(fixed 44% val, 3 seeds)", o_d, o_lo, o_hi, o_p, CC),
            ("fair nested KFold\n(24% held-out, $n{=}15$)", k.delta_auprc, k.boot_ci_lo,
             k.boot_ci_hi, k.perm_p_two_sided, "0.35")]
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for yi, (lab, d, lo, hi, p, col) in enumerate(rows):
        ax.plot([lo, hi], [yi, yi], color=col, lw=3, solid_capstyle="round")
        ax.plot(d, yi, "o", color=col, ms=8)
        ax.annotate(f"$\\Delta$={d:+.4f}, p={p:.3f}", (d, yi), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=9)
    ax.axvline(0, color="0.5", ls="--", lw=1)
    ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel(r"$\Delta$AUPRC (VQC-CLAQS $-$ control), GTE-small")
    save(fig, "gte_collapse_n15")
    print(f"   GTE biased d={o_d:+.4f} p={o_p:.3f}  ->  fair nested 24% d={k.delta_auprc:+.4f} p={k.perm_p_two_sided:.3f}")


if __name__ == "__main__":
    print(f"reading: {STRONGER}")
    zoo_forest_n15()
    gte_collapse_n15()
    print("done.")
