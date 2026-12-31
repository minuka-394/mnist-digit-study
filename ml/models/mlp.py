"""MLP (PyTorch)

What it does : Fully connected neural network on the flat 784 pixels.
Why tried    : The basic neural network, to compare with the CNN.
Good         : Learns non-linear patterns; fast prediction.
Bad          : Flattening loses 2-D structure; can overfit.
The network itself is defined in ml/nets.py.
"""
from ml.nets import TorchNet

NAME = "MLP (PyTorch)"
SPEC = dict(make=lambda **p: TorchNet("MLP", **p), pca=False, torch=True, 
    p={"epochs": (15, [3, 5, 10, 15, 30]), "lr": (0.001, [0.0001, 0.001, 0.01]),
           "hidden": (128, [64, 128, 256]), "dropout": (0.3, [0.0, 0.3, 0.5])},
    what="Fully connected neural network on the flat 784 pixels.",
    why="The basic neural network, to compare with the CNN.",
    good="Learns non-linear patterns; fast prediction.",
    bad="Flattening loses 2-D structure; can overfit.")
