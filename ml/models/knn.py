"""k-NN

What it does : Votes among the k most similar training images.
Why tried    : Shows how far plain similarity can go.
Good         : No real training; accurate when there is plenty of data.
Bad          : Stores the whole training set; prediction slows as data grows.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.neighbors import KNeighborsClassifier

NAME = "k-NN"
SPEC = dict(make=lambda **p: KNeighborsClassifier(**p), pca=True,
    p={"n_neighbors": (3, [1, 3, 5, 7, 9])},
    what="Votes among the k most similar training images.",
    why="Shows how far plain similarity can go.",
    good="No real training; accurate when there is plenty of data.",
    bad="Stores the whole training set; prediction slows as data grows.")
