"""Run every experiment and save tables and figures in results/.
python run_all.py          full data
python run_all.py --quick  small trial (do not report these numbers)"""
import os, sys, time
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from ml import data, models, clustering, evaluate
import extra_experiments

quick = "--quick" in sys.argv
new_only = "--new" in sys.argv      # keep existing results, run only methods not yet in the tables
os.makedirs("results/figures", exist_ok=True)
def table(rows, name): pd.DataFrame(rows).to_csv(f"results/{name}.csv", index=False)
def old(name): return pd.read_csv(f"results/{name}.csv").to_dict("records") if new_only else []
def fig(name): plt.tight_layout(); plt.savefig(f"results/figures/{name}.png", dpi=130); plt.close("all")
d = data.load()
n = 3000 if quick else None
y_test = d["y_test"]

# 1. input representation (validation only)
img = lambda A: A.reshape(-1, 28, 28)
S, ys = d["X_train"][:3000 if quick else 10000], d["y_train"][:3000 if quick else 10000]
pca = PCA(50, random_state=42).fit(S)
reps = {"raw pixels (784)": lambda A: A, "binary 1-bit (784)": lambda A: (A > 0.5).astype("float32"),
        "row+column sums (56)": lambda A: np.hstack([img(A).sum(1), img(A).sum(2)]) / 28,
        "4x4 block means (49)": lambda A: img(A).reshape(-1, 7, 4, 7, 4).mean((2, 4)).reshape(len(A), -1),
        "PCA (50)": pca.transform}
rows = []
for name, f in reps.items():
    A, B = f(S), f(d["X_val"])
    rows.append(dict(input=name, knn_val_acc=KNeighborsClassifier(3).fit(A, ys).score(B, d["y_val"]),
                     logreg_val_acc=LogisticRegression(max_iter=200).fit(A, ys).score(B, d["y_val"])))
table(rows, "representations")


# 2. classifiers: choose on validation, calibrate on calibration set, then test
final, tuning, noise, rely, absn = (old(n) for n in ["final_supervised", "tuning", "noise", "calibration", "abstention"])
roc, fitted = {}, {}
done = {row["model"] for row in final}
sigmas = [0.0, 0.1, 0.2, 0.3, 0.4]

def short_name(name):
    return name.split(" (")[0].replace(" ", "_").replace(":", "")

def finish(label, row, extra):
    model, prep = extra["model"], extra["prep"]
    cal = models.logits(model, prep(d["X_cal"]))
    T = evaluate.fit_temperature(cal, d["y_cal"])
    thr = evaluate.threshold_for(d["y_cal"], evaluate.probs(cal, T))
    t = time.time(); pred = model.predict(prep(d["X_test"])); sec = time.time() - t
    z = models.logits(model, prep(d["X_test"]))
    p = evaluate.probs(z, T)
    row = {**row, "model": label, "test_predict_s": sec, **evaluate.metrics(y_test, pred, z)}
    before, pts0 = evaluate.reliability(y_test, evaluate.probs(z))
    after, pts1 = evaluate.reliability(y_test, p)
    rely.append(dict(model=label, temperature=T, ECE_before=before, ECE_after=after))
    absn.append(dict(model=label, threshold=thr, **evaluate.abstain(y_test, p, thr)))
    final.append(row); fitted[label] = (model, prep)
    roc[label] = roc_curve(np.eye(10)[y_test].ravel(), evaluate.probs(z).ravel())[:2]
    for s in sigmas:
        q = evaluate.probs(models.logits(model, prep(evaluate.add_noise(d["X_test"], s))), T)
        noise.append(dict(model=label, sigma=s, accuracy=(q.argmax(1) == y_test).mean(),
                          **evaluate.abstain(y_test, q, thr)))
    short = short_name(label)
    ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues"); plt.title(label); fig("confusion_" + short)
    for pts, lbl in [(pts0, "before"), (pts1, "after")]: plt.plot(pts[:, 0], pts[:, 1], "o-", label=lbl)
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("confidence"); plt.ylabel("accuracy"); plt.title(label); plt.legend(); fig("reliability_" + short)
    for k in range(10):
        f, t_, _ = roc_curve(y_test == k, z[:, k]); plt.plot(f, t_, label=str(k))
    plt.xlim(0, 0.2); plt.ylim(0.8, 1); plt.xlabel("false positive rate"); plt.ylabel("true positive rate")
    plt.title(f"ROC per digit (zoomed): {label}"); plt.legend(); fig("roc_" + short)
    table(final, "final_supervised"); table(rely, "calibration"); table(absn, "abstention"); table(noise, "noise")
    print(label, f"test={row['accuracy']:.4f} ECE {before:.3f}->{after:.3f}", flush=True)

for name, spec in models.MODELS.items():
    if name in done or name == "CNN ensemble (deeper)": continue   # add_ensemble.py does this one
    defaults = {k: v[0] for k, v in spec["p"].items()}
    first, (_, choices) = next(iter(spec["p"].items()))
    if spec.get("torch") or name == "Autoencoder + classifier": choices = [defaults[first]]
    elif name == "SVM (RBF)": choices = [1.0, 5.0, 10.0, 20.0]
    elif len(choices) > 3: choices = choices[1:4]
    best = None
    for value in choices:
        params = {**defaults, first: value}
        if quick and spec.get("torch"): params["epochs"] = 2
        row, extra = models.run(name, d, params, n)
        tuning.append(row); print(name, params, f"val={row['val_acc']:.4f}", flush=True)
        if best is None or row["val_acc"] > best[0]["val_acc"]: best = (row, extra)
    table(tuning, "tuning")
    if best[1]["history"]:
        h = pd.DataFrame(best[1]["history"]).set_index("epoch")
        h[["train_acc", "val_acc"]].plot(title=name); fig("learning_accuracy_" + short_name(name))
        h[["train_loss", "val_loss"]].plot(title=name); fig("learning_loss_" + short_name(name))
    finish(name, *best)

for label, (f, t_) in roc.items(): plt.plot(f, t_, label=label)
plt.xlim(0, 0.1); plt.ylim(0.8, 1); plt.xlabel("false positive rate"); plt.ylabel("true positive rate")
plt.title("Micro-average ROC (zoomed)"); plt.legend(fontsize=6); fig("roc_all_models" if not new_only else "roc_new_models")
nt = pd.DataFrame(noise)
for col in ["accuracy", "coverage", "accepted_accuracy"]:
    nt.pivot(index="sigma", columns="model", values=col).plot(marker="o", title=col + " with Gaussian noise", figsize=(8, 5))
    plt.legend(fontsize=7); fig("noise_" + col)
plt.imshow(np.hstack([evaluate.add_noise(d["X_test"][:1], s)[0].reshape(28, 28) for s in sigmas]), cmap="gray"); plt.axis("off"); fig("noise_examples")

# 3. repeated runs: how much does accuracy change?
rows = old("repeated_runs")
for name in ["RNN: GRU"] if new_only else ["Random Forest", "MLP (PyTorch)", "RNN: GRU", "CNN (PyTorch)"]:
    for seed in [1, 2, 3]:
        p = {k: v[0] for k, v in models.MODELS[name]["p"].items()}
        if quick and "epochs" in p: p["epochs"] = 2
        row, _ = models.run(name, d, p, n, seed=seed); rows.append({"seed": seed, **row})
        print("repeat", name, seed, row["val_acc"], flush=True)
table(rows, "repeated_runs")

# 4. clustering: fitted on images only; labels used afterwards
m = 2000 if quick else 10000
X = d["X_train"][:m]
y_eval = d["y_train"][:m]
rows, keep, feats = old("final_unsupervised"), {}, {}
seen = {(q["features"], q["method"]) for q in rows}
for rep in ["Raw pixels", "PCA-50", "Autoencoder"]:
    feats[rep] = Z = clustering.features(X, rep)
    for name in clustering.INFO:
        if (rep, name) in seen and not (rep == "PCA-50" and name in ("Spectral",)): continue
        row, lab = clustering.cluster(name, Z)
        keep[(rep, name)] = lab
        if (rep, name) not in seen: rows.append({"features": rep, **row, **clustering.external_scores(y_eval, lab)})
        print(rep, name, "done", flush=True)
        table(rows, "final_unsupervised")
ks = []
for k in [5, 8, 10, 12, 15, 20]:
    row, lab = clustering.cluster("k-means", feats["PCA-50"], k)
    ks.append({"k": k, **row, **clustering.external_scores(y_eval, lab)})
table(ks, "kmeans_k")
pd.DataFrame(ks).plot(x="k", y=["WCSS", "silhouette", "ARI"], subplots=True, figsize=(6, 8), marker="o"); fig("cluster_k_choice")
E = TSNE(2, random_state=42, init="pca").fit_transform(feats["PCA-50"][:3000])
best = pd.DataFrame(rows).query("noise < 0.2").sort_values("ARI").iloc[-1]   # label-based: interpretation only
lab = keep[(best["features"], best["method"])]
a, ax = plt.subplots(1, 2, figsize=(13, 5))
for axis, c, t_ in [(ax[0], y_eval[:3000], "true digits"), (ax[1], lab[:3000], f"{best['method']} clusters")]:
    s = axis.scatter(E[:, 0], E[:, 1], c=c, s=3, cmap="tab10"); axis.set_title("t-SNE: " + t_); a.colorbar(s, ax=axis)
fig("cluster_tsne")
mix = pd.crosstab(pd.Series(lab, name="cluster"), pd.Series(y_eval, name="digit"))
mix.to_csv("results/cluster_digits.csv")
plt.imshow(mix.values, cmap="Blues"); plt.xlabel("true digit"); plt.ylabel("cluster"); plt.xticks(range(10))
for (i, j), v in np.ndenumerate(mix.values): plt.text(j, i, v, ha="center", va="center", fontsize=7)
fig("cluster_heatmap")
a, ax = plt.subplots(len(mix), 9, figsize=(9, len(mix)), squeeze=False)
for r, c in enumerate(mix.index):
    members = np.where(lab == c)[0]
    ax[r, 0].imshow(X[members].mean(0).reshape(28, 28), cmap="gray")
    for j, i in enumerate(members[:8]): ax[r, j + 1].imshow(X[i].reshape(28, 28), cmap="gray")
    for q in ax[r]: q.axis("off")
fig("cluster_examples")
extra_experiments.run(d, quick)
print("Done", flush=True)
