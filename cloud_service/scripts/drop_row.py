"""Drop (noise_param=0.005, seed=0) row from exp1 CSV so the retrain appends cleanly."""
import pandas as pd
from pathlib import Path

p = Path("noisy_results/csv/exp1_training_noise_sweep.csv")
df = pd.read_csv(p)
print(f"before: {len(df)} rows")
mask = (df["noise_param"] == 0.005) & (df["seed"] == 0)
print(f"dropping {mask.sum()} row(s) matching (noise_param=0.005, seed=0)")
df = df[~mask].reset_index(drop=True)
df.to_csv(p, index=False)
print(f"after:  {len(df)} rows  -> {p}")
