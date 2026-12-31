"""Metrics, calibration, abstention and Gaussian noise."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

def metrics(y, pred, scores):
    row = dict(accuracy=accuracy_score(y, pred))
    for avg in ("macro", "weighted", "micro"):
        p, r, f, _ = precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
        row.update({f"precision_{avg}": p, f"recall_{avg}": r, f"f1_{avg}": f})
    # one-vs-rest AUC for each digit, then the plain mean
    row["auc_macro"] = np.mean([roc_auc_score(y == k, scores[:, k]) for k in range(10)])
    return row

def fit_temperature(logits, y):
    """One number T fitted on the calibration set; it never changes the predicted digit."""
    nll = lambda t: -log_softmax(logits / np.exp(t), axis=1)[np.arange(len(y)), y].mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-6, 6), method="bounded").x))

def probs(logits, T=1.0):
    return softmax(logits / T, axis=1)

def reliability(y, p, bins=15):
    """Expected calibration error and the points of the reliability diagram."""
    conf, ok = p.max(1), p.argmax(1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    ece, pts = 0.0, []
    for b in range(bins):
        m = which == b
        if m.any():
            ece += m.mean() * abs(ok[m].mean() - conf[m].mean())
            pts.append((conf[m].mean(), ok[m].mean()))
    return float(ece), np.array(pts)

def threshold_for(y, p, target=0.995):
    """Smallest confidence threshold whose accepted calibration samples reach the target accuracy."""
    conf, ok = p.max(1), p.argmax(1) == y
    order = np.argsort(-conf)
    acc = np.cumsum(ok[order]) / np.arange(1, len(y) + 1)
    good = np.where(acc >= target)[0]
    return float(conf[order][good.max()]) if len(good) else 1.0

def abstain(y, p, threshold):
    keep = p.max(1) >= threshold
    return dict(coverage=float(keep.mean()),
                accepted_accuracy=float((p.argmax(1) == y)[keep].mean()) if keep.any() else np.nan)

def add_noise(X, sigma, seed=0):
    noise = np.random.default_rng(seed).normal(0, sigma, X.shape).astype("float32")
    return np.clip(X + noise, 0, 1)
