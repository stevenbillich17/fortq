"""Per-model summary of baseline_comparison.csv and the headline VQC-vs-classical contrast."""
import pandas as pd
from pathlib import Path

df = pd.read_csv("noisy_results/csv/baseline_comparison.csv")

# Drop vqc-ancilla — high drift on reload, likely sampled measurement / non-determinism.
df_clean = df[df["model"] != "vqc-ancilla"]

print("=== Per-model summary (noiseless, 3 seeds) ===")
g = (df_clean.groupby("model")
       .agg(auprc_mean=("val_auprc", "mean"),
            auprc_std =("val_auprc", "std"),
            ece_mean  =("val_ece",  "mean"),
            brier_mean=("val_brier", "mean"),
            n_params  =("n_params", "first"))
       .round({"auprc_mean": 4, "auprc_std": 4, "ece_mean": 3, "brier_mean": 3}))
g = g.sort_values("auprc_mean", ascending=False)
print(g.to_string())

print("\n=== Headline contrast (vs VQC-CLAQS noiseless) ===")
ref = g.loc["vqc-claqs", "auprc_mean"]
for model, row in g.iterrows():
    delta = row["auprc_mean"] - ref
    print(f"  {model:<14}  Δ = {delta:+.4f}  ({row['auprc_mean']:.4f})")

print("\n=== Where does noisy VQC-CLAQS land? ===")
exp1 = pd.read_csv("noisy_results/csv/exp1_training_noise_sweep.csv")
noisy = exp1[exp1["noise_param"] > 0].groupby("noise_param")["val_auprc"].mean().round(4)
print("Noisy VQC-CLAQS:")
for p, a in noisy.items():
    print(f"  p={p:<7}  AUPRC={a:.4f}")
print(f"\nClassical floor (linear, MLP, LSTM mean): "
      f"{g.loc[['linear','mlp','lstm'], 'auprc_mean'].mean():.4f}")
