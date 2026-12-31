"""CNN + augmentation

What it does : CNN trained on randomly shifted and rotated images.
Why tried    : Handwriting varies in position and slant.
Good         : Learns to ignore small shifts and rotations.
Bad          : Needs more epochs; each epoch is slower.
The network itself is defined in ml/nets.py.
"""
from ml.nets import TorchNet

NAME = "CNN + augmentation"
SPEC = dict(make=lambda **p: TorchNet("CNN", augment=True, **p), pca=False, torch=True, 
    p={"epochs": (15, [2, 5, 10, 15]), "lr": (0.001, [0.0001, 0.001, 0.01]),
           "hidden": (128, [64, 128, 256]), "dropout": (0.3, [0.0, 0.3, 0.5])},
    what="CNN trained on randomly shifted and rotated images.",
    why="Handwriting varies in position and slant.",
    good="Learns to ignore small shifts and rotations.",
    bad="Needs more epochs; each epoch is slower.")
