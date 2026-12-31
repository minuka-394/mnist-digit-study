"""RNN: LSTM

What it does : Reads the image as 28 rows, one after another, with a memory.
Why tried    : Required to compare a sequence model with image models.
Good         : Far fewer weights than the CNN.
Bad          : An image is not really a sequence; slower to train.
The network itself is defined in ml/nets.py.
"""
from ml.nets import TorchNet

NAME = "RNN: LSTM"
SPEC = dict(make=lambda **p: TorchNet("LSTM", **p), pca=False, torch=True, 
    p={"epochs": (10, [2, 5, 10, 15]), "lr": (0.001, [0.0001, 0.001, 0.01]),
           "hidden": (128, [64, 128, 256]), "dropout": (0.3, [0.0, 0.3, 0.5])},
    what="Reads the image as 28 rows, one after another, with a memory.",
    why="Required to compare a sequence model with image models.",
    good="Far fewer weights than the CNN.",
    bad="An image is not really a sequence; slower to train.")
