"""Load, check, normalise and split MNIST without leakage."""
import numpy as np
from sklearn.model_selection import train_test_split

SEED = 42

def load():
    z = np.load("data/mnist.npz")                  # same content as the two course CSV files
    X, y, X_test, y_test = z["X_train"], z["y_train"].astype(int), z["X_test"], z["y_test"].astype(int)
    assert X.shape == (60000, 784) and X_test.shape == (10000, 784)
    # leakage check: no test image may appear in the training file
    seen = {r.tobytes() for r in X}
    assert not any(r.tobytes() in seen for r in X_test), "test images found in training data"
    X, X_test = X.astype("float32"), X_test.astype("float32")
    X /= 255.0; X_test /= 255.0                    # fixed scale, in place to save memory
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=10000, stratify=y, random_state=SEED)
    # validation = choose settings; calibration = fit temperature and abstention threshold
    X_val, X_cal, y_val, y_cal = train_test_split(X_rest, y_rest, test_size=5000, stratify=y_rest, random_state=SEED)
    return dict(X_train=X_tr, y_train=y_tr, X_val=X_val, y_val=y_val,
                X_cal=X_cal, y_cal=y_cal, X_test=X_test, y_test=y_test)
