"""Extra studies: preprocessing, cross-validation, DBSCAN radius and k-means used as a classifier.
Everything is scored on validation data or training folds; the test set is not used."""
import numpy as np, pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from ml import preprocessing, clustering

def save(rows, name): pd.DataFrame(rows).to_csv(f"results/{name}.csv", index=False)

def run(d, quick=False):
    n = 2000 if quick else 10000
    X, y, Xv, yv = d["X_train"][:n], d["y_train"][:n], d["X_val"], d["y_val"]

    # 1. which preprocessing helps?
    rows = []
    for name, f in preprocessing.STEPS.items():
        A, B = f(X), f(Xv)
        for model, m in [("k-NN", KNeighborsClassifier(3)), ("Logistic Regression", LogisticRegression(C=0.1, max_iter=200)),
                         ("SVM (RBF)", SVC(C=5))]:
            rows.append(dict(preprocessing=name, model=model, val_acc=m.fit(A, y).score(B, yv)))
        print("preprocessing", name, flush=True)
    save(rows, "preprocessing")

    # 2. 5-fold cross-validation (PCA is refitted inside every fold, so no leakage)
    rows = []
    for name, m in [("k-NN", KNeighborsClassifier(3)), ("Logistic Regression", LogisticRegression(C=0.1, max_iter=200)),
                    ("SVM (RBF)", SVC(C=5))]:
        s = cross_val_score(make_pipeline(PCA(50, random_state=42), m), X, y,
                            cv=StratifiedKFold(5, shuffle=True, random_state=42))
        rows.append(dict(model=name, mean=s.mean(), std=s.std(), **{f"fold_{i+1}": v for i, v in enumerate(s)}))
    save(rows, "crossval")

    # 3. DBSCAN radius sweep
    Z = clustering.features(X, "PCA-50")
    rows = []
    for scale in [0.8, 0.9, 1.0, 1.1, 1.2, 1.35]:
        row, lab = clustering.cluster("DBSCAN", Z, eps_scale=scale)
        rows.append(dict(eps_scale=scale, clusters=row["clusters"], noise=row["noise"],
                         ARI=clustering.external_scores(y, lab)["ARI"]))
    save(rows, "dbscan_eps")

    # 4. k-means as a classifier: cluster without labels, then name each cluster by its majority digit
    pca = PCA(50, random_state=42).fit(d["X_train"])
    A, B = pca.transform(d["X_train"]), pca.transform(Xv)
    rows = []
    for k in [10, 20, 50, 100, 200]:
        km = MiniBatchKMeans(k, n_init=10, batch_size=2048, random_state=42).fit(A)
        names = np.array([np.bincount(d["y_train"][km.labels_ == c], minlength=10).argmax() for c in range(k)])
        rows.append(dict(clusters=k, val_acc=(names[km.predict(B)] == yv).mean()))
    save(rows, "kmeans_classifier")
