"""STEP 5 - UNSUPERVISED LEARNING: cluster images without labels.
Run the whole file, or one "# %%" cell at a time in VS Code."""

# %% choose method and features (code in ml/clustering.py)
from ml import data, clustering
METHOD = "k-means"        # see list(clustering.INFO)
FEATURES = "PCA-50"       # "Raw pixels", "PCA-50" or "Autoencoder"
d = data.load()
Z = clustering.features(d["X_train"][:10000], FEATURES)

# %% cluster (no labels), then score with labels
row, labels = clustering.cluster(METHOD, Z, k=10)
print(row)
print(clustering.external_scores(d["y_train"][:10000], labels))
