import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
from scipy import stats


def load_per_message_times(csv_path: Path) -> pd.Series:
    """Return the mean latency per message_id across all runs."""
    df = pd.read_csv(csv_path)
    return df.groupby("message_id")["embedding_time_ms"].mean()


def load_cross_run_cv(json_path: Path) -> float:
    with open(json_path) as f:
        data = json.load(f)
    return data.get("cross_run", {}).get("cv_pct", float("nan"))


def main(bench_dir: str, out_dir: str) -> None:
    bench_path = Path(bench_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(bench_path.glob("embedding_benchmark_*.csv"))
    if not csv_files:
        sys.exit(f"No embedding_benchmark_*.csv files found in {bench_dir}")

    model_names = [f.stem.replace("embedding_benchmark_", "") for f in csv_files]
    print(f"Found {len(model_names)} models: {model_names}\n")

    # Load per-message mean latency for each model
    series = {}
    for name, csv_file in zip(model_names, csv_files):
        series[name] = load_per_message_times(csv_file)

    # Align all series on message_id (inner join — only messages present in all models)
    combined = pd.DataFrame(series).dropna()
    n_messages = len(combined)
    print(f"Aligned message count: {n_messages}\n")

    # Pairwise Wilcoxon signed-rank tests (two-sided)
    pvalue_matrix = pd.DataFrame(index=model_names, columns=model_names, dtype=float)

    for i, m_a in enumerate(model_names):
        for j, m_b in enumerate(model_names):
            if i == j:
                pvalue_matrix.loc[m_a, m_b] = float("nan")
            elif i < j:
                a = combined[m_a].values
                b = combined[m_b].values
                result = stats.wilcoxon(a, b, alternative="two-sided")
                pvalue_matrix.loc[m_a, m_b] = result.pvalue
            else:
                pvalue_matrix.loc[m_a, m_b] = float("nan")  # upper triangle omitted

    pvalue_csv = out_path / "wilcoxon_pvalues.csv"
    pvalue_matrix.to_csv(pvalue_csv)
    print(f"Wilcoxon p-value matrix written to {pvalue_csv}")
    print("\nP-value matrix (lower triangle; p < 0.05 = significant difference):")
    print(pvalue_matrix.to_string(float_format="%.4f"))

    # CV% stability summary
    cv_rows = []
    for name in model_names:
        json_path = bench_path / f"embedding_benchmark_{name}.json"
        if json_path.exists():
            cv = load_cross_run_cv(json_path)
            cv_rows.append({"model": name, "cv_pct": cv})

    if cv_rows:
        cv_df = pd.DataFrame(cv_rows).sort_values("cv_pct")
        cv_csv = out_path / "cv_table.csv"
        cv_df.to_csv(cv_csv, index=False)
        print(f"\nCV% stability table written to {cv_csv}")
        print("\nCV% per model (lower = more stable; < 5% is thesis-defensible):")
        print(cv_df.to_string(index=False, float_format="%.2f"))

    # Mean latency summary table
    mean_latency = combined.mean().sort_values()
    print("\nMean latency per model (ms, ascending):")
    for model, ms in mean_latency.items():
        print(f"  {model:<40} {ms:.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wilcoxon significance tests for embedding latency")
    parser.add_argument("--dir", default="benchmarks_mem", help="Directory with benchmark CSVs/JSONs")
    parser.add_argument("--out", default="analysis", help="Output directory for result files")
    args = parser.parse_args()
    main(args.dir, args.out)
