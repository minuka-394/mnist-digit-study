"""Fit clustering on training images only, then place the unseen TEST images.
Test labels are used only to score. Run:  python cluster_test.py"""
import numpy as np, pandas as pd, torch
from sklearn.cluster import KMeans, MiniBatchKMeans, Birch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from ml import data, clustering
from ml.nets import train_autoencoder

d = data.load()
X, y, Xt, yt = d["X_train"][:10000], d["y_train"][:10000], d["X_test"], d["y_test"]
pca = PCA(50, random_state=42).fit(X)
enc, _ = train_autoencoder(X)
def code(A):
    with torch.no_grad(): return enc(torch.from_numpy(A)).numpy()
rows = []
for feats, f in [("Raw pixels", lambda A: A), ("PCA-50", pca.transform), ("Autoencoder", code)]:
    Z, Zt = f(X), f(Xt)
    for name, m in [("k-means", KMeans(10, n_init=4, random_state=42)),
                    ("Mini-batch k-means", MiniBatchKMeans(10, n_init=10, batch_size=1024, random_state=42)),
                    ("GMM", GaussianMixture(10, covariance_type="diag", random_state=42)),
                    ("BIRCH", Birch(n_clusters=10, threshold=0.5 if Z.shape[1] < 100 else 3.0))]:
        m.fit(Z)
        tr, te = clustering.external_scores(y, m.predict(Z)), clustering.external_scores(yt, m.predict(Zt))
        rows.append(dict(features=feats, method=name, train_ARI=tr["ARI"], test_ARI=te["ARI"], train_NMI=tr["NMI"], test_NMI=te["NMI"]))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv("results/clustering_test.csv", index=False)
