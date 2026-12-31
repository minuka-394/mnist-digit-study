"""STEP 6 - UNSUPERVISED ANALYSIS: compare the saved clustering results.
Run the whole file, or one "# %%" cell at a time in VS Code."""

# %% ranking table
import pandas as pd, matplotlib.pyplot as plt
u = pd.read_csv("results/final_unsupervised.csv").sort_values("ARI", ascending=False)
print(u[["features", "method", "ARI", "NMI", "silhouette", "seconds"]].to_string(index=False))

# %% chart
u.pivot(index="method", columns="features", values="ARI").plot.bar(figsize=(10, 5)); plt.tight_layout(); plt.show()
