"""Linear SVM

What it does : Widest straight margin between each digit and the rest.
Why tried    : Compared with the RBF SVM it shows the value of a curved kernel.
Good         : Small, fast to predict.
Bad          : Straight boundaries only.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.svm import LinearSVC

NAME = "Linear SVM"
SPEC = dict(make=lambda **p: LinearSVC(max_iter=3000, **p), pca=False,
    p={"C": (0.01, [0.001, 0.01, 0.1])},
    what="Widest straight margin between each digit and the rest.",
    why="Compared with the RBF SVM it shows the value of a curved kernel.",
    good="Small, fast to predict.",
    bad="Straight boundaries only.")
