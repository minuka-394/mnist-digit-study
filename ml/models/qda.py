"""QDA

What it does : Like LDA, but each digit has its own covariance (curved boundaries).
Why tried    : Tests whether LDA's shared-shape assumption was the problem.
Good         : Curved boundaries at very low cost.
Bad          : Needs PCA; still assumes Gaussian classes.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

NAME = "QDA"
SPEC = dict(make=lambda **p: QuadraticDiscriminantAnalysis(**p), pca=True,
    p={"reg_param": (0.0, [0.0, 0.01, 0.1])},
    what="Like LDA, but each digit has its own covariance (curved boundaries).",
    why="Tests whether LDA's shared-shape assumption was the problem.",
    good="Curved boundaries at very low cost.",
    bad="Needs PCA; still assumes Gaussian classes.")
