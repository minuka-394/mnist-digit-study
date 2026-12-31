"""Autoencoder + classifier

What it does : An autoencoder compresses images without labels; logistic regression then classifies the codes.
Why tried    : Tests whether features learned without labels help classification.
Good         : Very compact features; learns them without labels.
Bad          : Features are built to redraw images, not to separate digits.
Change the settings in p below (default, choices shown on the website).
"""
from ml.nets import AutoencoderClassifier

NAME = "Autoencoder + classifier"
SPEC = dict(make=lambda **p: AutoencoderClassifier(**p), pca=False,
    p={"code": (32, [16, 32, 64])},
    what="An autoencoder compresses images without labels; logistic regression then classifies the codes.",
    why="Tests whether features learned without labels help classification.",
    good="Very compact features; learns them without labels.",
    bad="Features are built to redraw images, not to separate digits.")
