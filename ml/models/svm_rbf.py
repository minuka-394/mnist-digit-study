"""SVM (RBF)

What it does : Curved boundaries through a radial kernel.
Why tried    : The strongest classical method for this kind of data.
Good         : Very accurate curved boundaries.
Bad          : Training time grows quickly with data; needs tuning.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.svm import SVC

NAME = "SVM (RBF)"
SPEC = dict(make=lambda **p: SVC(cache_size=1000, **p), pca=True,
    p={"C": (5.0, [0.5, 1.0, 5.0, 10.0])},
    what="Curved boundaries through a radial kernel.",
    why="The strongest classical method for this kind of data.",
    good="Very accurate curved boundaries.",
    bad="Training time grows quickly with data; needs tuning.")
