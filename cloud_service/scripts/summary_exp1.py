import pandas as pd
from pathlib import Path

p = Path("noisy_results/csv/exp1_training_noise_sweep.csv")
df = pd.read_csv(p)
print(f"rows: {len(df)}")
print(f"unique (noise_param, seed): {df.duplicated(['noise_param','seed']).sum()} dup(s)")

print("\n=== per-noise AUPRC ===")
g = df.groupby("noise_param")["val_auprc"].agg(["mean", "std", "min", "max", "count"]).round(4)
print(g)

print("\n=== per-noise ECE ===")
g = df.groupby("noise_param")["val_ece"].agg(["mean", "std"]).round(4)
print(g)

print("\n=== per-noise Brier ===")
g = df.groupby("noise_param")["val_brier"].agg(["mean", "std"]).round(4)
print(g)

print("\n=== per-noise best_epoch (trained rows only) ===")
trained = df[df["best_epoch"].notna()]
g = trained.groupby("noise_param")["best_epoch"].agg(["mean", "min", "max", "count"])
print(g)
