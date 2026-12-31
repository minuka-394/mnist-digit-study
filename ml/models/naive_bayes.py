"""Naive Bayes

What it does : Probability model that treats every feature as independent.
Why tried    : A very cheap probabilistic baseline.
Good         : Extremely fast and tiny.
Bad          : Assumes features are independent, which pixels are not.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.naive_bayes import GaussianNB

NAME = "Naive Bayes"
SPEC = dict(make=lambda **p: GaussianNB(**p), pca=True,
    p={"var_smoothing": (1e-9, [1e-9, 1e-3, 1e-2])},
    what="Probability model that treats every feature as independent.",
    why="A very cheap probabilistic baseline.",
    good="Extremely fast and tiny.",
    bad="Assumes features are independent, which pixels are not.")
