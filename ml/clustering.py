"""Clustering on image features ONLY. Nothing here except external_scores() ever sees a label."""
import time
import numpy as np, torch
from ml.nets import train_autoencoder
from sklearn.cluster import KMeans, MiniBatchKMeans, AgglomerativeClustering, SpectralClustering, DBSCAN, Birch, HDBSCAN
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score, homogeneity_completeness_v_measure)

INFO = {
 "k-means": ("Fast, simple, centroids are viewable images.", "Needs k; assumes round, similar-sized clusters."),
 "Mini-batch k-means": ("Much faster on large data.", "Can be less stable than k-means."),
 "GMM": ("Gaussian components with soft membership.", "Diagonal covariance is a strong assumption."),
 "Agglomerative (Ward)": ("Gives a hierarchy; no random start.", "High memory; only practical on a subset."),
 "Spectral": ("Finds curved, non-round groups.", "Expensive; only practical on a subset."),
 "DBSCAN": ("Finds its own cluster count and marks noise.", "Very sensitive to radius; poor in high dimensions."),
 "HDBSCAN": ("DBSCAN that handles clusters of different density.", "Can mark many images as noise."),
 "BIRCH": ("Builds a compact tree summary; suits large data.", "Assumes round clusters."),
}

def features(X, kind):
    if kind == "Raw pixels": return X
    if kind == "PCA-50": return PCA(50, random_state=42).fit_transform(X)
    enc, _ = train_autoencoder(X)                 # no labels involved
    with torch.no_grad(): return enc(torch.from_numpy(X)).numpy()

def cluster(name, Z, k=10, eps_scale=1.0, seed=42):
    """Returns (scores that need no labels, cluster number of every image)."""
    if name == "DBSCAN":
        d = NearestNeighbors(n_neighbors=10).fit(Z).kneighbors(Z)[0][:, -1]
        m = DBSCAN(eps=float(np.median(d)) * eps_scale, min_samples=10)
    elif name == "HDBSCAN":
        m = HDBSCAN(min_cluster_size=50, min_samples=10, copy=True)
    else:
        m = {"BIRCH": lambda: Birch(n_clusters=k, threshold=0.5 if Z.shape[1] < 100 else 3.0),
             "k-means": lambda: KMeans(k, n_init=4, random_state=seed),
             "Mini-batch k-means": lambda: MiniBatchKMeans(k, n_init=10, batch_size=1024, random_state=seed),
             "GMM": lambda: GaussianMixture(k, covariance_type="diag", random_state=seed),
             "Agglomerative (Ward)": lambda: AgglomerativeClustering(k),
             "Spectral": lambda: SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                                    assign_labels="kmeans", random_state=seed)}[name]()
    t = time.time(); lab = m.fit_predict(Z); sec = time.time() - t
    keep = lab != -1
    n = len(set(lab[keep]))
    row = dict(method=name, images=len(Z), clusters=n, noise=1 - keep.mean(), seconds=sec)
    if 1 < n < keep.sum():
        row.update(silhouette=silhouette_score(Z[keep], lab[keep], sample_size=min(5000, keep.sum()), random_state=42),
                   davies_bouldin=davies_bouldin_score(Z[keep], lab[keep]),
                   calinski_harabasz=calinski_harabasz_score(Z[keep], lab[keep]))
    if name in ("k-means", "Mini-batch k-means"): row["WCSS"] = m.inertia_
    return row, lab

def external_scores(labels_true, lab):
    """Evaluation only, after clustering is finished."""
    h, c, v = homogeneity_completeness_v_measure(labels_true, lab)
    return dict(ARI=adjusted_rand_score(labels_true, lab), NMI=normalized_mutual_info_score(labels_true, lab),
                homogeneity=h, completeness=c, v_measure=v)
