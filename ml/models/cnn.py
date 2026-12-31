"""CNN (PyTorch)

What it does : Small filters slide over the 28x28 image.
Why tried    : Images have local shapes that a CNN is built to find.
Good         : Uses the 2-D image structure; very accurate.
Bad          : Slow to train without a GPU; harder to explain.
The network itself is defined in ml/nets.py.
"""
from ml.nets import TorchNet

NAME = "CNN (PyTorch)"
SPEC = dict(make=lambda **p: TorchNet("CNN", **p), pca=False, torch=True, 
    p={"epochs": (10, [2, 5, 10, 15]), "lr": (0.001, [0.0001, 0.001, 0.01]),
           "hidden": (128, [64, 128, 256]), "dropout": (0.3, [0.0, 0.3, 0.5])},
    what="Small filters slide over the 28x28 image.",
    why="Images have local shapes that a CNN is built to find.",
    good="Uses the 2-D image structure; very accurate.",
    bad="Slow to train without a GPU; harder to explain.")
