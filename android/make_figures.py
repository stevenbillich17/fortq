from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# ----------------------------------------------------------------------------
# Paths — adb pull nested the dirs one level deeper than the script expects.
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
EMB_DIR = ROOT / "benchmarks_mem" / "benchmarks_mem"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

# Models excluded from the analysis (non-existent model whose benchmark was a
# spurious artifact — never produced real embeddings).
EXCLUDE_MODELS = {"jina_v5_nano_class_onnx"}

# Quantized / int8 models vs their full-precision counterparts.
QUANT_MODELS = {
    "bge_small_en_v15_int8_onnx",
    "e5_small_v2_int8_onnx",
    "gte_small_quant_onnx",
    "jina_v5_nano_int8_onnx",
}
QUANT_PAIRS = [
    ("bge_small_en_v15_onnx", "bge_small_en_v15_int8_onnx"),
    ("e5_small_v2_onnx", "e5_small_v2_int8_onnx"),
    ("gte_small_onnx", "gte_small_quant_onnx"),
    ("jina_v5_nano_onnx", "jina_v5_nano_int8_onnx"),
]


def short(name: str) -> str:
    """Compact label for plotting."""
    return name.replace("_onnx", "").replace("_v15", "").replace("_l6_v2", "")


# ----------------------------------------------------------------------------
# Load embedding benchmarks (per-run JSON stats + per-message CSV).
# ----------------------------------------------------------------------------
def load_embedding() -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    per_msg_frames = []

    for jpath in sorted(EMB_DIR.glob("embedding_benchmark_*.json")):
        name = jpath.stem.replace("embedding_benchmark_", "")
        if name in EXCLUDE_MODELS:
            continue
        data = json.loads(jpath.read_text())
        runs = pd.DataFrame(data["per_run_stats"])

        # Recompute cross-run stability from per-run means.
        run_means = runs["mean_ms"].to_numpy()
        cv_all = 100.0 * run_means.std(ddof=1) / run_means.mean()

        # Robust: drop the single worst run (thermal-throttling guard).
        if len(run_means) > 2:
            kept = np.sort(run_means)[:-1]
            cv_robust = 100.0 * kept.std(ddof=1) / kept.mean()
            mean_robust = kept.mean()
        else:
            cv_robust, mean_robust = cv_all, run_means.mean()

        summary_rows.append(
            {
                "model": name,
                "label": short(name),
                "quantized": name in QUANT_MODELS,
                "mean_ms": run_means.mean(),
                "mean_ms_robust": mean_robust,
                "std_ms": run_means.std(ddof=1),
                "cv_pct": cv_all,
                "cv_pct_robust": cv_robust,
                "median_ms": runs["median_ms"].median(),
                "p95_ms": runs["p95_ms"].median(),
                "max_run_mean_ms": run_means.max(),
                "min_run_mean_ms": run_means.min(),
                "heap_peak_mb": runs["heap_peak_mb"].max(),
                "native_heap_peak_mb": runs["native_heap_peak_mb"].max(),
                "model_loaded": data["model"].get("model_loaded", None),
            }
        )

        cpath = EMB_DIR / f"embedding_benchmark_{name}.csv"
        if cpath.exists():
            df = pd.read_csv(cpath)
            df["model"] = name
            df["label"] = short(name)
            per_msg_frames.append(df)

    summary = pd.DataFrame(summary_rows).sort_values("mean_ms").reset_index(drop=True)
    per_msg = pd.concat(per_msg_frames, ignore_index=True)
    return summary, per_msg


def load_kfold() -> pd.DataFrame:
    rows = []
    for jpath in sorted(EMB_DIR.glob("embedding_kfold_*.json")):
        name = jpath.stem.replace("embedding_kfold_", "")
        if name in EXCLUDE_MODELS:
            continue
        data = json.loads(jpath.read_text())
        for fold in data["folds"]:
            rows.append(
                {
                    "model": name,
                    "label": short(name),
                    "fold_id": fold["fold_id"],
                    "avg_char_count": fold.get("avg_char_count"),
                    "mean_ms": fold["mean_ms"],
                    "median_ms": fold["median_ms"],
                    "p95_ms": fold["p95_ms"],
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def save(fig, stem: str) -> None:
    """Write a figure as both PNG (quick preview) and PDF (vector, for LaTeX).

    The PDF is the one to drop into the thesis via \\includegraphics — it stays
    sharp at any zoom. ``savefig.bbox = "tight"`` is set globally above, so both
    outputs are cropped to the drawn content.
    """
    fig.savefig(FIG_DIR / f"{stem}.png")
    fig.savefig(FIG_DIR / f"{stem}.pdf")


def fig_latency_bars(emb: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 8))
    palette = ["#d1495b" if q else "#3a7ca5" for q in emb["quantized"]]
    ax.barh(emb["label"], emb["mean_ms"], xerr=emb["std_ms"],
            color=palette, capsize=3)
    ax.set_xlabel("Mean embedding latency (ms)\nerror bar = cross-run σ (N=5)")
    ax.invert_yaxis()

    handles = [plt.Rectangle((0, 0), 1, 1, color="#3a7ca5"),
               plt.Rectangle((0, 0), 1, 1, color="#d1495b")]
    ax.legend(handles, ["full precision", "quantized (int8)"], loc="lower right")
    fig.tight_layout()
    save(fig, "01_latency_bars")
    plt.close(fig)


def fig_cv_stability(emb: pd.DataFrame) -> None:
    df = emb.sort_values("cv_pct_robust")
    fig, ax = plt.subplots(figsize=(12, 8))
    x = np.arange(len(df))
    ax.barh(x - 0.2, df["cv_pct"], height=0.4, color="#bbbbbb",
            label="CV incl. all runs")
    ax.barh(x + 0.2, df["cv_pct_robust"], height=0.4, color="#3a7ca5",
            label="CV excl. worst run (throttle-guarded)")
    ax.set_yticks(x)
    ax.set_yticklabels(df["label"])
    ax.axvline(5, color="#d1495b", ls="--", lw=2, label="5% target")
    ax.set_xlabel("Cross-run coefficient of variation (%)")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    save(fig, "02_cv_stability")
    plt.close(fig)


def fig_kfold(kfold: pd.DataFrame) -> None:
    order = (kfold.groupby("label")["mean_ms"].mean()
             .sort_values().index.tolist())
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.stripplot(data=kfold, x="mean_ms", y="label", order=order,
                  hue="fold_id", palette="viridis", s=10, ax=ax)
    # connect folds with the per-model mean
    means = kfold.groupby("label")["mean_ms"].mean().reindex(order)
    ax.scatter(means.values, range(len(order)), marker="|", s=600,
               color="black", zorder=5, label="model mean")
    ax.set_xlabel("Per-fold mean embedding latency (ms)")
    ax.legend(title="fold", bbox_to_anchor=(1.02, 1), loc="upper left")
    save(fig, "03_kfold_embedding")
    plt.close(fig)


def fig_latency_vs_tokens(per_msg: pd.DataFrame) -> None:
    # per-message mean latency across runs
    agg = (per_msg.groupby(["label", "message_id"])
           .agg(token_count=("token_count", "first"),
                ms=("embedding_time_ms", "mean"))
           .reset_index())
    labels = sorted(agg["label"].unique())
    ncol = 4
    nrow = int(np.ceil(len(labels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4 * nrow),
                             sharex=True)
    axes = axes.flatten()
    for i, lab in enumerate(labels):
        a = agg[agg["label"] == lab]
        ax = axes[i]
        ax.scatter(a["token_count"], a["ms"], s=8, alpha=0.3, color="#3a7ca5")
        rho, _ = stats.spearmanr(a["token_count"], a["ms"])
        # linear fit for the eye
        if a["token_count"].nunique() > 1:
            coef = np.polyfit(a["token_count"], a["ms"], 1)
            xs = np.array([a["token_count"].min(), a["token_count"].max()])
            ax.plot(xs, np.polyval(coef, xs), color="#d1495b", lw=2)
        ax.set_title(f"{lab}\nSpearman ρ={rho:.2f}", fontsize=12)
        ax.set_xlabel("token count")
        ax.set_ylabel("ms")
    for j in range(len(labels), len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    save(fig, "04_latency_vs_tokens")
    plt.close(fig)


# Four models highlighted in the thesis discussion. The 12-panel grid above
# squeezes each panel too small to read, so this gives the subset a 2x2 layout.
FOCUS_LABELS = ["all_minilm", "bge_small_en", "e5_small_v2", "distilbert"]


def fig_latency_vs_tokens_focus(per_msg: pd.DataFrame) -> None:
    """Enhanced latency-vs-length scatter for a 4-model subset (2x2 grid).

    Same construction as fig_latency_vs_tokens but limited to FOCUS_LABELS, so
    each panel has room for larger markers and a readable regression line. Each
    model keeps its own x-range (different tokenizers => different token counts),
    so axes are not shared.
    """
    agg = (per_msg.groupby(["label", "message_id"])
           .agg(token_count=("token_count", "first"),
                ms=("embedding_time_ms", "mean"))
           .reset_index())
    present = set(agg["label"])
    labels = [lab for lab in FOCUS_LABELS if lab in present]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.flatten()
    for i, lab in enumerate(labels):
        a = agg[agg["label"] == lab]
        ax = axes[i]
        ax.scatter(a["token_count"], a["ms"], s=22, alpha=0.35,
                   color="#3a7ca5", edgecolor="none")
        rho, _ = stats.spearmanr(a["token_count"], a["ms"])
        if a["token_count"].nunique() > 1:
            coef = np.polyfit(a["token_count"], a["ms"], 1)
            xs = np.array([a["token_count"].min(), a["token_count"].max()])
            ax.plot(xs, np.polyval(coef, xs), color="#d1495b", lw=2.5,
                    label=f"{coef[0]:.3f} ms/token")
            ax.legend(loc="upper left", fontsize=12, frameon=False)
        ax.set_title(f"{lab}   (Spearman ρ={rho:.2f})", fontsize=15)
        ax.set_xlabel("token count")
        ax.set_ylabel("embedding latency (ms)")
    for j in range(len(labels), len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    save(fig, "04b_latency_vs_tokens_focus")
    plt.close(fig)


# Thesis-style display names, so the emitted table matches the hand-written
# tables in benchmark_results.tex rather than the raw script labels.
PRETTY_NAMES = {
    "tinybert": "TinyBERT",
    "all_minilm": "MiniLM",
    "mobilebert": "MobileBERT",
    "distilbert": "DistilBERT",
    "bge_small_en": "BGE-small",
    "bge_small_en_int8": r"BGE-small\,\texttt{int8}",
    "e5_small_v2": "E5-small",
    "e5_small_v2_int8": r"E5-small\,\texttt{int8}",
    "gte_small": "GTE-small",
    "gte_small_quant": r"GTE-small\,\texttt{quant}",
    "jina_v5_nano": "Jina-nano",
    "jina_v5_nano_int8": r"Jina-nano\,\texttt{int8}",
}


def table_memory(emb: pd.DataFrame) -> None:
    """Write per-model peak memory as a LaTeX table (replaces the 05 figure).

    The twelve-model memory comparison is too busy as a grouped bar chart, so
    it is emitted as a booktabs table to analysis/memory_table.tex, ready to
    \\input into the thesis. Style mirrors tab:bench:latency.
    """
    df = emb.sort_values("native_heap_peak_mb")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\begin{tabular}{@{}lrr@{}}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Native heap peak} & \textbf{Java heap peak} \\",
        r"               & (MB)                      & (MB)                    \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        name = PRETTY_NAMES.get(r["label"], r["label"].replace("_", r"\_"))
        if r["quantized"]:
            name += r"\textsuperscript{\,\dag}"
        lines.append(
            f"{name} & ${r['native_heap_peak_mb']:.0f}$ & "
            f"${r['heap_peak_mb']:.0f}$ \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Peak memory footprint per model, native heap and Java heap, "
        r"ordered by native-heap peak. \textsuperscript{\dag}\,marks an "
        r"\texttt{int8} quantised model. The full-precision Jina model is the "
        r"only one to exceed a gigabyte of native heap and the sole "
        r"out-of-memory risk on the device; the MiniLM/MobileBERT/TinyBERT "
        r"family occupies the safe $110$--$135$\,MB band.}",
        r"\label{tab:bench:memory}",
        r"\end{table}",
        "",
    ]
    (ROOT / "memory_table.tex").write_text("\n".join(lines), encoding="utf-8")


def fig_quant_tradeoff(emb: pd.DataFrame) -> None:
    by_model = emb.set_index("model")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    width = 0.35

    full_lat, quant_lat, labels, x = _pairs(by_model, "mean_ms_robust")
    axes[0].bar(x - width / 2, full_lat, width, color="#3a7ca5", label="full")
    axes[0].bar(x + width / 2, quant_lat, width, color="#d1495b", label="int8")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Mean latency (ms, robust)")
    axes[0].legend()

    full_mem, quant_mem, labels, x = _pairs(by_model, "native_heap_peak_mb")
    axes[1].bar(x - width / 2, full_mem, width, color="#3a7ca5", label="full")
    axes[1].bar(x + width / 2, quant_mem, width, color="#d1495b", label="int8")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("Native heap peak (MB)")
    axes[1].legend()

    fig.tight_layout()
    save(fig, "06_quant_tradeoff")
    plt.close(fig)


def _pairs(by_model, col):
    labels, full_vals, quant_vals = [], [], []
    for a, b in QUANT_PAIRS:
        if a in by_model.index and b in by_model.index:
            labels.append(short(a))
            full_vals.append(by_model.loc[a, col])
            quant_vals.append(by_model.loc[b, col])
    return full_vals, quant_vals, labels, np.arange(len(labels))


def fig_distributions(per_msg: pd.DataFrame, emb: pd.DataFrame) -> None:
    order = emb.sort_values("median_ms")["label"].tolist()
    fig, ax = plt.subplots(figsize=(14, 9))
    sns.boxplot(data=per_msg, x="embedding_time_ms", y="label", order=order,
                showfliers=False, color="#3a7ca5", ax=ax)
    ax.set_xlabel("Per-message embedding latency (ms) — outliers hidden")
    ax.set_ylabel("")
    save(fig, "07_distributions")
    plt.close(fig)


def fig_wilcoxon(per_msg: pd.DataFrame, emb: pd.DataFrame) -> None:
    """Signed median pairwise latency difference, ordered fastest->slowest.

    Every pair is significant at p<0.05 (see wilcoxon_pvalues.csv), so a
    binary significance grid is uninformative; the useful quantity is how
    much faster row model is than column model, in ms.
    """
    order = emb.sort_values("median_ms")["label"].tolist()
    pivot = (per_msg.groupby(["message_id", "label"])["embedding_time_ms"]
             .mean().unstack())[order].dropna()
    models = list(pivot.columns)
    n = len(models)
    diff = np.full((n, n), np.nan)
    pmat = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i != j:
                d = pivot.iloc[:, i] - pivot.iloc[:, j]
                diff[i, j] = np.median(d)
                pmat[i, j] = stats.wilcoxon(
                    pivot.iloc[:, i], pivot.iloc[:, j],
                    alternative="two-sided").pvalue

    pd.DataFrame(pmat, index=models, columns=models).to_csv(
        ROOT / "wilcoxon_pvalue_matrix.csv")

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(diff, mask=np.isnan(diff), cmap="RdBu_r", center=0,
                annot=True, fmt=".1f", annot_kws={"size": 11},
                linewidths=0.5, linecolor="white",
                cbar_kws={"label": "median(row − col) latency (ms)"},
                xticklabels=models, yticklabels=models, ax=ax)
    plt.xticks(rotation=45, ha="right")
    save(fig, "08_pairwise_latency_gap")
    plt.close(fig)


# ----------------------------------------------------------------------------
def main() -> None:
    emb, per_msg = load_embedding()
    kfold = load_kfold()

    emb.to_csv(ROOT / "summary_embedding.csv", index=False)
    kfold.to_csv(ROOT / "summary_kfold.csv", index=False)

    fig_latency_bars(emb)
    fig_cv_stability(emb)
    fig_kfold(kfold)
    fig_latency_vs_tokens(per_msg)
    fig_latency_vs_tokens_focus(per_msg)
    table_memory(emb)
    fig_quant_tradeoff(emb)
    fig_distributions(per_msg, emb)
    fig_wilcoxon(per_msg, emb)

    # Console summary for writing up findings.
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\n=== EMBEDDING SUMMARY (sorted by mean latency) ===")
    print(emb[["label", "mean_ms", "mean_ms_robust", "std_ms", "cv_pct",
               "cv_pct_robust", "median_ms", "p95_ms", "native_heap_peak_mb",
               "model_loaded"]].to_string(index=False, float_format="%.2f"))
    print("\n=== K-FOLD spread (embedding): max-min fold mean per model ===")
    spread = (kfold.groupby("label")["mean_ms"]
              .agg(["mean", "min", "max"]))
    spread["fold_cv_pct"] = (kfold.groupby("label")["mean_ms"]
                             .std(ddof=1) / spread["mean"] * 100)
    print(spread.sort_values("mean").to_string(float_format="%.2f"))
    print(f"\nFigures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
