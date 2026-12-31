"""Decision Tree

What it does : A chain of yes/no questions about pixels.
Why tried    : Easy to explain, and the building block of the forests.
Good         : Easy to explain; very fast prediction.
Bad          : Overfits and is weak on pixel data.
Change the settings in p below (default, choices shown on the website).
"""
from sklearn.tree import DecisionTreeClassifier

NAME = "Decision Tree"
SPEC = dict(make=lambda **p: DecisionTreeClassifier(random_state=42, **p), pca=False,
    p={"max_depth": (15, [5, 10, 15, 25, None])},
    what="A chain of yes/no questions about pixels.",
    why="Easy to explain, and the building block of the forests.",
    good="Easy to explain; very fast prediction.",
    bad="Overfits and is weak on pixel data.")
