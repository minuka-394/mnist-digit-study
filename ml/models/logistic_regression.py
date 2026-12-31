"""Logistic Regression

What it does : One linear score per digit, turned into probabilities.
Why tried    : The simplest baseline: anything more complex must beat it.
Good         : Simple, fast to predict, very small model; a good baseline.
Bad          : Only straight (linear) boundaries, so it misses stroke shapes.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.linear_model import LogisticRegression

NAME = "Logistic Regression"
SPEC = dict(make=lambda **p: LogisticRegression(max_iter=100, **p), pca=False,
    p={"C": (0.1, [0.01, 0.1, 1.0, 10.0])},
    what="One linear score per digit, turned into probabilities.",
    why="The simplest baseline: anything more complex must beat it.",
    good="Simple, fast to predict, very small model; a good baseline.",
    bad="Only straight (linear) boundaries, so it misses stroke shapes.")
