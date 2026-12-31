"""CNN + noise training

What it does : CNN trained on clean images plus copies with Gaussian noise.
Why tried    : Makes the model keep working when images are noisy.
Good         : Keeps working on noisy images.
Bad          : Trains on twice as many images.
The network itself is defined in ml/nets.py.
"""
from ml.nets import TorchNet

NAME = "CNN + noise training"
SPEC = dict(make=lambda **p: TorchNet("CNN", **p), pca=False, torch=True, noise=0.2, 
    p={"epochs": (10, [2, 5, 10, 15]), "lr": (0.001, [0.0001, 0.001, 0.01]),
           "hidden": (128, [64, 128, 256]), "dropout": (0.3, [0.0, 0.3, 0.5])},
    what="CNN trained on clean images plus copies with Gaussian noise.",
    why="Makes the model keep working when images are noisy.",
    good="Keeps working on noisy images.",
    bad="Trains on twice as many images.")
