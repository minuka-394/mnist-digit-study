"""Preprocessing steps that can be switched on and compared. All work on flat 784-value images
scaled 0..1, image by image, so nothing is learned from validation or test data."""
import numpy as np
from scipy import ndimage

def deskew(X):
    """Straighten slanted digits using image moments."""
    out = np.empty_like(X)
    r, c = np.mgrid[:28, :28]
    for n, flat in enumerate(X):
        img = flat.reshape(28, 28); s = img.sum()
        mr, mc = (r * img).sum() / s, (c * img).sum() / s
        var = ((r - mr) ** 2 * img).sum() / s
        skew = ((r - mr) * (c - mc) * img).sum() / s / var if var > 1e-2 else 0.0
        m = np.array([[1, 0], [skew, 1]])
        offset = np.array([mr, mc]) - m @ np.array([13.5, 13.5])
        out[n] = np.clip(ndimage.affine_transform(img, m, offset=offset, order=1), 0, 1).ravel()
    return out

STEPS = {
    "Scaled 0-1 (used)": lambda X: X,
    "Binary (1 bit)": lambda X: (X > 0.5).astype("float32"),
    "Deskewed": deskew,
    "Row + column sums (56)": lambda X: np.hstack([X.reshape(-1, 28, 28).sum(1), X.reshape(-1, 28, 28).sum(2)]) / 28,
    "4x4 block means (49)": lambda X: X.reshape(-1, 7, 4, 7, 4).mean((2, 4)).reshape(len(X), -1),
}

def to_mnist(img):
    """Make a drawing or photo look like MNIST: white digit on black, longest side 20 pixels,
    centre of mass in the middle of a 28 x 28 frame. img: 2-D array, 0..255 or 0..1."""
    from PIL import Image
    a = np.asarray(img, dtype="float32")
    a /= max(a.max(), 1e-6)
    if np.median(np.r_[a[0], a[-1], a[:, 0], a[:, -1]]) > 0.5: a = 1 - a      # dark ink on light paper
    a[a < 0.2] = 0
    ys, xs = np.nonzero(a)
    if not len(ys): return np.zeros(784, dtype="float32")
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = 20 / max(a.shape)
    size = (max(1, round(a.shape[1] * s)), max(1, round(a.shape[0] * s)))
    small = np.asarray(Image.fromarray((a * 255).astype("uint8")).resize(size, Image.LANCZOS), dtype="float32") / 255
    r, c = np.mgrid[:small.shape[0], :small.shape[1]]
    top = int(np.clip(round(13.5 - (r * small).sum() / small.sum()), 0, 28 - small.shape[0]))
    left = int(np.clip(round(13.5 - (c * small).sum() / small.sum()), 0, 28 - small.shape[1]))
    out = np.zeros((28, 28), dtype="float32")
    out[top:top + small.shape[0], left:left + small.shape[1]] = small
    return out.ravel()
