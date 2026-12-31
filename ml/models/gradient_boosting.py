"""Gradient Boosting

What it does : Trees added one by one, each correcting earlier mistakes.
Why tried    : Covers the boosting family named in the brief.
Good         : Strong ensemble that corrects its own errors.
Bad          : Slow to train; several settings.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.ensemble import HistGradientBoostingClassifier

NAME = "Gradient Boosting"
SPEC = dict(make=lambda **p: HistGradientBoostingClassifier(random_state=42, **p), pca=True,
    p={"max_iter": (100, [50, 100, 200])},
    what="Trees added one by one, each correcting earlier mistakes.",
    why="Covers the boosting family named in the brief.",
    good="Strong ensemble that corrects its own errors.",
    bad="Slow to train; several settings.")
