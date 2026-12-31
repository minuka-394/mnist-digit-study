"""LDA

What it does : Models each digit as a Gaussian with a shared covariance.
Why tried    : Shows what a classical statistical method achieves with no tuning.
Good         : Fast, no tuning, also reduces dimensions.
Bad          : Linear; assumes each digit is Gaussian with the same spread.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

NAME = "LDA"
SPEC = dict(make=lambda **p: LinearDiscriminantAnalysis(**p), pca=False,
    p={"solver": ("svd", ["svd"])},
    what="Models each digit as a Gaussian with a shared covariance.",
    why="Shows what a classical statistical method achieves with no tuning.",
    good="Fast, no tuning, also reduces dimensions.",
    bad="Linear; assumes each digit is Gaussian with the same spread.")
