"""Makes the data behind the analysis charts: ROC curves, per-digit precision and recall, confusion
matrices, accuracy per epoch and accuracy against training-set size.   python analysis_data.py
Each model is retrained with the settings already chosen on validation; nothing is chosen here."""
import ast
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve, precision_recall_fscore_support, confusion_matrix
from ml import data, models, evaluate

def save(rows, name): pd.DataFrame(rows).to_csv(f"results/{name}.csv", index=False)

d = data.load()
y = d["y_test"]
final = pd.read_csv("results/final_supervised.csv").set_index("model")
grid = np.concatenate([[0], np.logspace(-4, 0, 90)])
roc, digit, conf, hist, check = [], [], [], [], []
for name in (m for m in models.MODELS if m != "CNN ensemble (deeper)"):
    row, extra = models.run(name, d, ast.literal_eval(final.settings[name]))
    X = extra["prep"](d["X_test"])
    z = models.logits(extra["model"], X); pred = extra["model"].predict(X); p = evaluate.probs(z)
    for label, truth, score in [("all", np.eye(10)[y].ravel(), p.ravel())] + [(str(k), y == k, z[:, k]) for k in range(10)]:
        f, t, _ = roc_curve(truth, score)
        roc += [dict(model=name, digit=label, fpr=a, tpr=b) for a, b in zip(grid, np.interp(grid, f, t))]
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, zero_division=0)
    digit += [dict(model=name, digit=k, precision=pr[k], recall=rc[k], f1=f1[k]) for k in range(10)]
    m = confusion_matrix(y, pred)
    conf += [dict(model=name, true=i, predicted=j, count=int(m[i, j])) for i in range(10) for j in range(10)]
    hist += [dict(model=name, **h) for h in (extra["history"] or [])]
    check.append(dict(model=name, accuracy_now=float((pred == y).mean()), accuracy_saved=final.accuracy[name]))
    save(roc, "roc_points"); save(digit, "per_digit"); save(conf, "confusion"); save(hist, "history"); save(check, "curve_check")
    print(name, check[-1]["accuracy_now"], check[-1]["accuracy_saved"], flush=True)

sizes = []
for name in ["Logistic Regression", "k-NN", "SVM (RBF)", "Random Forest", "MLP (PyTorch)", "CNN (PyTorch)"]:
    for n in [1000, 5000, 10000, 20000, 50000]:
        row, _ = models.run(name, d, ast.literal_eval(final.settings[name]), n)
        sizes.append(dict(model=name, images=n, val_acc=row["val_acc"], train_acc=row["train_acc"], train_s=row["train_s"]))
        save(sizes, "size_curve"); print("size", name, n, row["val_acc"], flush=True)
print("Done", flush=True)
