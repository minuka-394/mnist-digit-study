"""STEP 4 - SUPERVISED ANALYSIS: compare the saved results of all classifiers.
Run the whole file, or one "# %%" cell at a time in VS Code."""

# %% ranking table
import pandas as pd, matplotlib.pyplot as plt
f = pd.read_csv("results/final_supervised.csv").sort_values("accuracy", ascending=False)
print(f[["model", "val_acc", "accuracy", "f1_macro", "auc_macro", "train_s", "size_mb"]].to_string(index=False))

# %% chart
f.set_index("model")[["train_acc", "val_acc", "accuracy"]].plot.bar(ylim=(0.8, 1.01), figsize=(12, 5))
plt.tight_layout(); plt.show()
