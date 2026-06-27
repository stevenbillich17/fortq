from __future__ import annotations
import pathlib
import traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE.parent / "experiments" / "experiment_robust" / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 8.6,
    "legend.frameon": False,
})
QB, CC, BL, GD = "#1f77b4", "#d62728", "#7f7f7f", "#2ca02c"   # quantum, control, neutral, good
ENC = {"all_minilm_l6_v2": "MiniLM", "distilbert": "DistilBERT", "gte_small_onnx": "GTE-small",
       "mobilebert_onnx": "MobileBERT", "tinybert": "TinyBERT", "bge_small_en_v15_onnx": "BGE-small",
       "e5_small_v2_onnx": "E5-small", "jina_v5_nano_class_onnx": "Jina"}
HEAD = {"qnn": "QNN", "vqc-amp": "VQC-Amp", "vqc-claqs": "VQC-CLAQS (n=4)", "vqc": "angle VQC",
        "vqc-claqs-classical": "matched control"}


def rd(name):
    return pd.read_csv(RESULTS / name)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {name}.pdf / .png")


# ------------------------------------------------- T2 CLAQS-4 (make_all.py _forest style)
def claqs4_kfold():
    """Chunked VQC-CLAQS (n_chunks=4, q_depth=8) minus its matched control,
    PM held-out, fair StratifiedKFold (24% folds), n=15 = 5 folds x 3 seeds.
    Same forest look as the zoo / gte_collapse figures: a 95% bootstrap-CI line
    per encoder with the delta point and the permutation p; the nested-CV check
    on GTE-small is the square. Red = CI excludes 0, grey = tie. All tie."""
    df = rd("claqs4_matched_control_kfold.csv")
    s = df[df.split == "pm"].copy().sort_values("delta_auprc")
    rows = [(ENC.get(r.encoder, r.encoder), r.delta_auprc, r.boot_ci_lo,
             r.boot_ci_hi, r.perm_p_two_sided, "o") for _, r in s.iterrows()]
    try:
        ng = rd("claqs4_matched_control_nested.csv")
        ng = ng[(ng.split == "pm") & (ng.encoder == "gte_small_onnx")].iloc[0]
        rows.append(("GTE-small\n(nested CV)", ng.delta_auprc, ng.boot_ci_lo,
                     ng.boot_ci_hi, ng.perm_p_two_sided, "s"))
    except Exception:
        pass
    fig, ax = plt.subplots(figsize=(7.0, 0.62 * len(rows) + 1.5))
    for yi, (lab, d, lo, hi, p, mk) in enumerate(rows):
        sig = hi < 0 or lo > 0
        col = CC if sig else "0.35"
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.6, solid_capstyle="round")
        ax.plot(d, yi, mk, color=col, ms=7)
        ax.annotate(f"$\\Delta$={d:+.4f}, p={p:.2f}", (hi, yi), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8, color="0.4")
    ax.axvline(0, color="0.5", ls="--", lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-0.0085, 0.016)
    ax.margins(y=0.12)
    ax.set_xlabel(r"$\Delta$AUPRC  (chunked VQC-CLAQS $n_{\mathrm{chunks}}{=}4$ $-$ matched control)")

    save(fig, "claqs4_kfold")
    print("    T2 PM gaps:", [(r[0].replace(chr(10), ' '), round(r[1], 4)) for r in rows])


# ------------------------------------------- T3 sparse win (make_all.py sparse_seeds style)
def sparse_seeds_robust():
    """Replacement for the original sparse_seeds figure, same bar + per-run-cross
    style, but now n=30 (10 seeds x 3 sparsity patterns) per bar and with a NEW
    capacity-matched control next to the original depth-matched one. PM held-out,
    512-token DistilBERT/GTE caches. Each bar = mean AUPRC, each X = one run.
    Param counts in the labels: circuit 1002, depth-matched 1482, cap.-matched 978.
    DistilBERT shows the win; GTE-small shows it ties the capacity-matched control."""
    sp = rd("sparse_replication.csv")
    models = ["vqc-sparse", "classical-sparse", "classical-sparse-matched"]
    cats = ["sparse\ncircuit\n(1002 p)", "depth-matched\ncontrol\n(1482 p)",
            "cap.-matched\ncontrol\n(978 p)"]
    cols = [QB, CC, "#f2a0a0"]
    encs = [("distilbert", "DistilBERT  (circuit wins both controls)"),
            ("gte_small_onnx", "GTE-small  (ties the cap.-matched control)")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for ax, (enc, ttl) in zip(axes, encs):
        sub = sp[sp.encoder == enc]
        means = [sub[sub.model == m].pm_auprc.mean() for m in models]
        ax.bar(np.arange(3), means, 0.62, color=cols, alpha=.5, edgecolor=cols, lw=1.8)
        for xi, m in enumerate(models):
            ys = sub[sub.model == m].pm_auprc.values
            ax.plot(np.full_like(ys, xi, dtype=float), ys, "x", color="#1a1a2e", ms=7, mew=1.6)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(cats, fontsize=8.0)
        ax.set_title(ttl, fontsize=10)
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylim(0.78, 0.96)
    axes[0].set_ylabel("PM held-out AUPRC")
    save(fig, "sparse_seeds_robust")
    for enc, _ in encs:
        sub = sp[sp.encoder == enc]
        print(f"    T3 {enc} PM means:",
              {m: round(sub[sub.model == m].pm_auprc.mean(), 4) for m in models})


# ----------------------------------------------------------------- T4 depth
# def depth_study():
#     """Left: PM gap vs circuit depth (flat). Right: gradient variance vs depth
#     (no decay => no barren-plateau onset at 8 qubits)."""
#     d = rd("depth_matched_control.csv")
#     dpm = d[d.split == "pm"].sort_values("q_depth")
#     g = rd("depth_grad_stats.csv")
#     gq = g[g.model == "qnn"].groupby("q_depth")["grad_var"].mean()

#     fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.4))
#     ax[0].errorbar(dpm.q_depth, dpm.delta_auprc,
#                    yerr=[dpm.delta_auprc - dpm.boot_ci_lo, dpm.boot_ci_hi - dpm.delta_auprc],
#                    fmt="o-", color=QB, capsize=4, ms=6, lw=1.6)
#     ax[0].axhline(0, color=BL, lw=1, ls="--")
#     ax[0].set_xscale("log", base=2)
#     ax[0].set_xticks(dpm.q_depth)
#     ax[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
#     ax[0].set_xlabel("circuit depth $L$ (layers)")
#     ax[0].set_ylabel(r"$\Delta$ AUPRC (QNN $-$ control), PM")
#     ax[0].grid(alpha=.25)

#     ax[1].plot(gq.index, gq.values, "o-", color=QB, ms=6, lw=1.6)
#     ax[1].set_xscale("log", base=2)
#     ax[1].set_yscale("log")
#     ax[1].set_xticks(gq.index)
#     ax[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
#     ax[1].set_xlabel("circuit depth $L$ (layers)")
#     ax[1].set_ylabel(r"mean gradient variance $\mathrm{Var}[\partial_\theta]$")
#     ax[1].grid(alpha=.25, which="both")
#     save(fig, "depth_study")
#     print("    T4 PM gap by depth:", dict(zip(dpm.q_depth, dpm.delta_auprc.round(4))))
#     print("    T4 grad var by depth:", {k: f"{v:.2e}" for k, v in gq.items()})
def depth_study():
    """Left: PM gap vs circuit depth (flat). Right: gradient variance vs depth
    (no decay => no barren-plateau onset at 8 qubits)."""
    d = rd("depth_matched_control.csv")
    dpm = d[d.split == "pm"].sort_values("q_depth")

    g = rd("depth_grad_stats.csv")
    gq = g[g.model == "qnn"].groupby("q_depth")["grad_var"].mean()

    fig, ax = plt.subplots(
        1, 2,
        figsize=(9.6, 3.5),
        constrained_layout=True
    )

    ax[0].errorbar(
        dpm.q_depth,
        dpm.delta_auprc,
        yerr=[
            dpm.delta_auprc - dpm.boot_ci_lo,
            dpm.boot_ci_hi - dpm.delta_auprc
        ],
        fmt="o-",
        color=QB,
        capsize=4,
        ms=6,
        lw=1.6
    )
    ax[0].axhline(0, color=BL, lw=1, ls="--")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(dpm.q_depth)
    ax[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[0].set_xlabel(r"circuit depth $L$ (layers)")
    ax[0].set_ylabel(r"$\Delta$ AUPRC (QNN $-$ control), Held-out", labelpad=6)
    ax[0].grid(alpha=.25)

    ax[1].plot(gq.index, gq.values, "o-", color=QB, ms=6, lw=1.6)
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xticks(gq.index)
    ax[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[1].set_xlabel(r"circuit depth $L$ (layers)")

    # Shorter label avoids collision with the left subplot.
    ax[1].set_ylabel(
        r"mean grad. variance $\mathrm{Var}[\partial_\theta]$",
        labelpad=6
    )

    ax[1].grid(alpha=.25, which="both")

    # Optional: helps keep labels inside the saved image even if your save()
    # function does not pass bbox_inches="tight".
    fig.align_ylabels(ax)

    save(fig, "depth_study")

    print("    T4 PM gap by depth:", dict(zip(dpm.q_depth, dpm.delta_auprc.round(4))))
    print("    T4 grad var by depth:", {k: f"{v:.2e}" for k, v in gq.items()})

# --------------------------------------------------------- T5 entanglement
def entanglement_ablation():
    """Entangled - product (CNOTs removed) angle circuit. PM and NAT, n=15.
    CI-positive: the entangling ring does measurable work in the circuit."""
    e = rd("entanglement_ablation_stats.csv")
    e = e.set_index("split").loc[["pm", "nat"]].reset_index()
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    x = np.arange(len(e))
    ax.bar(x, e.delta_auprc, width=0.5, color=GD,
           yerr=[e.delta_auprc - e.boot_ci_lo, e.boot_ci_hi - e.delta_auprc],
           capsize=6, edgecolor="black", lw=0.6)
    ax.axhline(0, color=BL, lw=1, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(["Held-out", "NAT"])
    ax.set_ylabel(r"$\Delta$ AUPRC (entangled $-$ product)")
    ax.grid(axis="y", alpha=.25)
    save(fig, "entanglement_ablation")
    print("    T5 gaps:", dict(zip(e.split, e.delta_auprc.round(4))))


# ----------------------------------------------------------------- T6 noise
def noise_training():
    """AUPRC (PM held-out) vs depolarizing training noise p, per head, faceted
    by encoder. Flat everywhere => no differential quantum fragility to p<=0.3."""
    n = rd("noise_training_gpu.csv")
    pm = n[n.split == "pm"]
    encs = [e for e in ["distilbert", "gte_small_onnx", "bge_small_en_v15_onnx", "e5_small_v2_onnx"]
            if e in pm.encoder.unique()]
    heads = ["vqc-claqs", "qnn", "vqc-claqs-classical"]
    col = {"vqc-claqs": QB, "qnn": "#88c0e0", "vqc-claqs-classical": CC}
    fig, axes = plt.subplots(1, len(encs), figsize=(3.2 * len(encs), 3.4), sharey=True)
    if len(encs) == 1:
        axes = [axes]
    for ax, enc in zip(axes, encs):
        sub = pm[pm.encoder == enc]
        for h in heads:
            hh = sub[sub.model == h]
            if not len(hh):
                continue
            m = hh.groupby("noise_p")["auprc"].mean()
            ls = "--" if h == "vqc-claqs-classical" else "-"
            ax.plot(m.index, m.values, ls, marker="o", ms=4, color=col[h],
                    label=HEAD.get(h, h))
        ax.set_xscale("symlog", linthresh=1e-3)
        ax.set_title(ENC.get(enc, enc))
        ax.set_xlabel(r"training depolarizing $p$")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("PM held-out AUPRC")
    axes[-1].legend(loc="lower left")
    save(fig, "noise_training")
    print("    T6 encoders plotted:", encs)


# ------------------------------------------------------------------ T7 TOST
def tost_equivalence():
    """Minimum detectable effect (80% power) per matched-control cell, with the
    pre-declared delta=0.005 equivalence margin. n=5 cells are mostly above the
    line (underpowered); the new n=15 CLAQS-4 GTE cell is at/below it."""
    t = rd("tost_equivalence.csv")
    t = t[t.quantum == "vqc-claqs"].copy()
    t["key"] = t.encoder.map(ENC).fillna(t.encoder) + "  (" + t.study.str.replace("kfold_2026-06-01", "KFold n=5", regex=False).str.replace("claqs4_T2", "CLAQS-4 n=15", regex=False).str.replace("claqs4_T8_nested", "nested n=15", regex=False) + ")"
    t = t.sort_values("mde_80pct_power")
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    y = np.arange(len(t))
    colors = [GD if eq == "EQUIVALENT" else (QB if n15 else BL)
              for eq, n15 in zip(t.equivalence, t.n_obs == 15)]
    ax.barh(y, t.mde_80pct_power, color=colors, edgecolor="black", lw=0.4, height=0.7)
    ax.axvline(0.005, color=CC, lw=1.5, ls="--", label=r"equivalence margin $\delta=0.005$")
    ax.set_yticks(y)
    ax.set_yticklabels(t.key, fontsize=7.6)
    ax.set_xlabel("minimum detectable effect at 80% power (AUPRC)")
    ax.set_title("Most old $n{=}5$ ties are underpowered;\nthe new $n{=}15$ CLAQS-4 cell can certify equivalence")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=.25)
    save(fig, "tost_equivalence")
    print("    T7 equivalent cells:",
          list(t[t.equivalence == "EQUIVALENT"].encoder + "/" + t[t.equivalence == "EQUIVALENT"].study))


def main():
    figs = [claqs4_kfold, sparse_seeds_robust, depth_study,
            entanglement_ablation, noise_training, tost_equivalence]
    print(f"Reading CSVs from: {RESULTS}")
    print(f"Writing figures to: {FIG}\n")
    ok = 0
    for f in figs:
        try:
            f()
            ok += 1
        except Exception as e:
            print(f"  [SKIP] {f.__name__}: {e}")
            traceback.print_exc()
    print(f"\nDone: {ok}/{len(figs)} figures generated.")


if __name__ == "__main__":
    main()
