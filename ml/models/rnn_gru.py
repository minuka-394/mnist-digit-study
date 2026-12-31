"""RNN: GRU

What it does : A simpler RNN that reads the image row by row.
Why tried    : A lighter alternative to LSTM.
Good         : Small and accurate.
Bad          : Row order hides vertical structure.
The network itself is defined in ml/nets.py.
"""
from ml.nets import TorchNet

NAME = "RNN: GRU"
SPEC = dict(make=lambda **p: TorchNet("GRU", **p), pca=False, torch=True, 
    p={"epochs": (10, [2, 5, 10, 15]), "lr": (0.001, [0.0001, 0.001, 0.01]),
           "hidden": (128, [64, 128, 256]), "dropout": (0.3, [0.0, 0.3, 0.5])},
    what="A simpler RNN that reads the image row by row.",
    why="A lighter alternative to LSTM.",
    good="Small and accurate.",
    bad="Row order hides vertical structure.")
