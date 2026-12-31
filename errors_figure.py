"""Draws the test-set mistakes of the saved best model (CNN ensemble). Run:  python errors_figure.py"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ml import data
from ml.models.cnn_ensemble import load_saved

d = data.load()
pred = load_saved().predict(d["X_test"])
wrong = np.where(pred != d["y_test"])[0]
print("test accuracy", 1 - len(wrong) / 10000, "errors", len(wrong))
fig, ax = plt.subplots(4, 8, figsize=(10, 6))
for a in ax.ravel(): a.axis("off")
for a, i in zip(ax.ravel(), wrong[:32]):
    a.imshow(d["X_test"][i].reshape(28, 28), cmap="gray"); a.set_title(f"{d['y_test'][i]} read as {pred[i]}", fontsize=9)
plt.tight_layout(); plt.savefig("results/figures/errors_best.png", dpi=150)
