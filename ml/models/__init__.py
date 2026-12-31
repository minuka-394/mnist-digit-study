"""Every classifier lives in its own file in this folder. This file collects them
and holds run(), which trains on TRAINING data and scores on VALIDATION data only."""
import importlib, pickle, time
import numpy as np
from sklearn.decomposition import PCA
from ml import evaluate

FILES = ["logistic_regression", "lda", "qda", "naive_bayes", "knn", "svm_linear", "svm_rbf", "decision_tree",
         "random_forest", "extra_trees", "gradient_boosting", "autoencoder_classifier", "mlp", "rnn_lstm",
         "rnn_gru", "cnn", "cnn_augmented", "cnn_noise", "cnn_ensemble"]
_mods = [importlib.import_module(f"ml.models.{f}") for f in FILES]
MODELS = {m.NAME: m.SPEC for m in _mods}
SOURCE = {m.NAME: f"ml/models/{f}.py" for f, m in zip(FILES, _mods)}

def verdict(acc, gap):
    """Our own rule of thumb; state it in the report."""
    q = "Good enough" if acc >= 0.97 else "Acceptable" if acc >= 0.93 else "Not good enough"
    fit = "overfitting" if gap > 0.03 else "underfitting" if acc < 0.90 else "good fit"
    return f"{q}, {fit}"

def logits(model, X):
    """Raw class scores for any model (used for ROC, calibration and abstention)."""
    if hasattr(model, "predict_proba") and not hasattr(model, "net"):
        return np.log(model.predict_proba(X) + 1e-6)
    return np.asarray(model.decision_function(X), dtype="float64")

def run(name, data, params=None, n_train=None, progress=None, seed=None, augment=0.0):
    """Fit on training data and score on VALIDATION. The test set is not touched here."""
    spec = MODELS[name]
    params = params or {k: v[0] for k, v in spec["p"].items()}
    X, y = data["X_train"][:n_train], data["y_train"][:n_train]
    Xv, yv = data["X_val"], data["y_val"]
    model = spec["make"](**params)
    if seed is not None:
        if spec.get("torch"): model.seed = seed
        elif "random_state" in model.get_params(): model.set_params(random_state=seed)
        i = np.random.RandomState(seed).choice(len(X), int(0.9 * len(X)), replace=False)
        X, y = X[i], y[i]
    augment = augment or spec.get("noise", 0.0)
    if augment:                                   # add noisy copies of the TRAINING images only
        X = np.vstack([X, evaluate.add_noise(X, augment, seed=1)]); y = np.concatenate([y, y])
    t = time.time()
    pca = PCA(50, random_state=42).fit(X) if spec["pca"] else None    # training data only
    prep = (lambda A: pca.transform(A)) if pca is not None else (lambda A: A)
    Z = prep(X)
    if spec.get("torch"): model.fit(Z, y, prep(Xv), yv, progress)
    else: model.fit(Z, y)
    fit_s = time.time() - t
    t = time.time(); pred = model.predict(prep(Xv)); pred_s = time.time() - t
    i = np.random.RandomState(0).choice(len(Z), min(5000, len(Z)), replace=False)
    train_acc = float((model.predict(Z[i]) == y[i]).mean())
    val_acc = float((pred == yv).mean())
    size = (sum(p.numel() for p in model.net.parameters()) * 4 if spec.get("torch") else len(pickle.dumps(model))) / 1e6
    row = dict(model=name, settings=str(params), train_images=len(y), train_acc=train_acc, val_acc=val_acc,
               train_s=fit_s, predict_s=pred_s, size_mb=size, verdict=verdict(val_acc, train_acc - val_acc))
    return row, dict(model=model, prep=prep, pred=pred, history=getattr(model, "history", None))
