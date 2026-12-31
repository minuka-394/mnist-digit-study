"""Trains the deeper CNN ensemble, adds its scores to results/ and saves its weights.
Run after run_all.py and analysis_data.py:   python add_ensemble.py"""
import time
import numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, precision_recall_fscore_support, confusion_matrix
from ml import data, models, evaluate

name = "CNN ensemble (deeper)"
d = data.load(); y = d["y_test"]
row, extra = models.run(name, d)
model = extra["model"]
torch.save(model.net.state_dict(), "results/cnn_ensemble.pt")
print("validation", row["val_acc"], "single networks", model.member_val, flush=True)

def add(table, rows):
    """Replace this model's rows in results/<table>.csv."""
    old = pd.read_csv(f"results/{table}.csv")
    pd.concat([old[old.model != name], pd.DataFrame(rows)])[old.columns].to_csv(f"results/{table}.csv", index=False)

def fig(f): plt.tight_layout(); plt.savefig(f"results/figures/{f}.png", dpi=130); plt.close("all")

cal = models.logits(model, d["X_cal"])
T = evaluate.fit_temperature(cal, d["y_cal"])
thr = evaluate.threshold_for(d["y_cal"], evaluate.probs(cal, T))
t = time.time(); pred = model.predict(d["X_test"]); sec = time.time() - t
z = models.logits(model, d["X_test"]); p = evaluate.probs(z, T)
add("final_supervised", [{**row, "test_predict_s": sec, **evaluate.metrics(y, pred, z)}])
before, pts0 = evaluate.reliability(y, evaluate.probs(z)); after, pts1 = evaluate.reliability(y, p)
add("calibration", [dict(model=name, temperature=T, ECE_before=before, ECE_after=after)])
add("abstention", [dict(model=name, threshold=thr, **evaluate.abstain(y, p, thr))])
noise = []
for s in [0.0, 0.1, 0.2, 0.3, 0.4]:
    q = evaluate.probs(models.logits(model, evaluate.add_noise(d["X_test"], s)), T)
    noise.append(dict(model=name, sigma=s, accuracy=(q.argmax(1) == y).mean(), **evaluate.abstain(y, q, thr)))
add("noise", noise)
m = confusion_matrix(y, pred)
add("confusion", [dict(model=name, true=i, predicted=j, count=int(m[i, j])) for i in range(10) for j in range(10)])
pr, rc, f1, _ = precision_recall_fscore_support(y, pred, zero_division=0)
add("per_digit", [dict(model=name, digit=k, precision=pr[k], recall=rc[k], f1=f1[k]) for k in range(10)])
grid = np.concatenate([[0], np.logspace(-4, 0, 90)])
roc = []
for label, truth, score in [("all", np.eye(10)[y].ravel(), evaluate.probs(z).ravel())] + [(str(k), y == k, z[:, k]) for k in range(10)]:
    f, tp, _ = roc_curve(truth, score)
    roc += [dict(model=name, digit=label, fpr=a, tpr=b) for a, b in zip(grid, np.interp(grid, f, tp))]
add("roc_points", roc)
add("history", [dict(model=name, **h) for h in model.history])
ConfusionMatrixDisplay.from_predictions(y, pred, cmap="Blues"); plt.title(name); fig("confusion_CNN_ensemble")
for pts, lbl in [(pts0, "before"), (pts1, "after")]: plt.plot(pts[:, 0], pts[:, 1], "o-", label=lbl)
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("confidence"); plt.ylabel("accuracy"); plt.title(name); plt.legend(); fig("reliability_CNN_ensemble")
h = pd.DataFrame(model.history).set_index("epoch")
h[["train_acc", "val_acc"]].plot(title=name); fig("learning_accuracy_CNN_ensemble")
h[["train_loss", "val_loss"]].plot(title=name); fig("learning_loss_CNN_ensemble")
wrong = np.where(pred != y)[0]
f, ax = plt.subplots(4, 8, figsize=(10, 6))
for a in ax.ravel(): a.axis("off")
for a, i in zip(ax.ravel(), wrong[:32]):
    a.imshow(d["X_test"][i].reshape(28, 28), cmap="gray"); a.set_title(f"{y[i]} read as {pred[i]}", fontsize=9)
fig("errors_best")
print("TEST", (pred == y).mean(), "errors", len(wrong), flush=True)
