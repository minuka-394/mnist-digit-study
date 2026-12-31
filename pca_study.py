"""How many principal components? Validation set only; 10,000 training images.  Run:  python pca_study.py"""
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from ml import data, clustering

d = data.load()
X, y, Xv, yv = d["X_train"][:10000], d["y_train"][:10000], d["X_val"], d["y_val"]
rows = []
for n in [10, 20, 30, 50, 80, 120]:
    p = PCA(n, random_state=42).fit(X)
    A, B = p.transform(X), p.transform(Xv)
    _, lab = clustering.cluster("k-means", A)
    rows.append(dict(components=n, variance=p.explained_variance_ratio_.sum(),
                     knn=KNeighborsClassifier(5).fit(A, y).score(B, yv), svm=SVC(C=5).fit(A, y).score(B, yv),
                     kmeans_ARI=clustering.external_scores(y, lab)["ARI"]))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/pca_study.csv", index=False)
