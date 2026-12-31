"""Random Forest

What it does : Many random trees vote.
Why tried    : Tests how much averaging fixes a single tree.
Good         : Robust, little tuning, far better than one tree.
Bad          : Large model; ignores image layout.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.ensemble import RandomForestClassifier

NAME = "Random Forest"
SPEC = dict(make=lambda **p: RandomForestClassifier(n_jobs=-1, random_state=42, **p), pca=False,
    p={"n_estimators": (100, [25, 50, 100, 200])},
    what="Many random trees vote.",
    why="Tests how much averaging fixes a single tree.",
    good="Robust, little tuning, far better than one tree.",
    bad="Large model; ignores image layout.")
