"""Extra Trees

What it does : A forest whose split points are also chosen at random.
Why tried    : A faster, more random variant to compare with Random Forest.
Good         : Fast training, accurate.
Bad          : Very large model file.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.ensemble import ExtraTreesClassifier

NAME = "Extra Trees"
SPEC = dict(make=lambda **p: ExtraTreesClassifier(n_jobs=-1, random_state=42, **p), pca=False,
    p={"n_estimators": (100, [50, 100, 200])},
    what="A forest whose split points are also chosen at random.",
    why="A faster, more random variant to compare with Random Forest.",
    good="Fast training, accurate.",
    bad="Very large model file.")
