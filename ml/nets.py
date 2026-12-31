"""The PyTorch networks: MLP, CNN, LSTM, GRU and the autoencoder."""
import copy, math
import numpy as np, torch
from torch import nn
from sklearn.linear_model import LogisticRegression

class RowRNN(nn.Module):
    """The 28 rows of an image are read as a sequence of 28 steps with 28 values each."""
    def __init__(self, kind, hidden, dropout):
        super().__init__()
        self.rnn = getattr(nn, kind)(28, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.out = nn.Linear(hidden, 10)
    def forward(self, x):
        h, _ = self.rnn(x.reshape(-1, 28, 28))
        return self.out(h[:, -1])            # state after the last row

def shift_rotate(x, degrees=10, pixels=2):
    """Random small rotation and shift of a batch (augmentation, training images only)."""
    n = len(x)
    a = (torch.rand(n) * 2 - 1) * math.radians(degrees)
    t = (torch.rand(n, 2) * 2 - 1) * (2 * pixels / 28)
    m = torch.stack([torch.cos(a), -torch.sin(a), t[:, 0], torch.sin(a), torch.cos(a), t[:, 1]], 1).reshape(n, 2, 3)
    g = nn.functional.affine_grid(m.to(x.device), (n, 1, 28, 28), align_corners=False)
    return nn.functional.grid_sample(x.reshape(n, 1, 28, 28), g, align_corners=False).reshape(n, 784)

def train_autoencoder(X, code=32, seed=42):
    """Learns to redraw images; stops when held-out reconstruction error stops improving. No labels."""
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, code))
    dec = nn.Sequential(nn.ReLU(), nn.Linear(code, 128), nn.ReLU(), nn.Linear(128, 784), nn.Sigmoid())
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=0.001)
    T = torch.from_numpy(X); cut = int(0.9 * len(T)); best = 1e9
    for epoch in range(100):
        for i in torch.randperm(cut).split(256):
            loss = nn.functional.mse_loss(dec(enc(T[i])), T[i]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): held = nn.functional.mse_loss(dec(enc(T[cut:])), T[cut:]).item()
        if held > best * 0.995: break
        best = held
    return enc, dec

class AutoencoderClassifier:
    def __init__(self, code=32): self.code = int(code)
    def encode(self, X):
        with torch.no_grad(): return self.enc(torch.from_numpy(X)).numpy()
    def fit(self, X, y):
        self.enc, _ = train_autoencoder(X, self.code)
        self.clf = LogisticRegression(max_iter=300).fit(self.encode(X), y)
        return self
    def predict(self, X): return self.clf.predict(self.encode(X))
    def predict_proba(self, X): return self.clf.predict_proba(self.encode(X))
    def get_params(self): return {"code": self.code}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class TorchNet:
    """PyTorch MLP, CNN, LSTM or GRU with early stopping on validation loss."""
    def __init__(self, kind="CNN", epochs=10, lr=0.001, batch=128, dropout=0.3, hidden=128, seed=42, augment=False):
        self.augment = augment
        self.kind, self.epochs, self.lr, self.batch = kind, int(epochs), float(lr), int(batch)
        self.dropout, self.hidden, self.seed = float(dropout), int(hidden), int(seed)

    def _net(self):
        if self.kind in ("LSTM", "GRU"):
            return RowRNN(self.kind, self.hidden, self.dropout)
        if self.kind == "MLP":      # input: flat 784 vector
            return nn.Sequential(nn.Linear(784, self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
                                 nn.Linear(self.hidden, 10))
        return nn.Sequential(       # input: 28x28 image (NOT flattened)
            nn.Unflatten(1, (1, 28, 28)),
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(self.dropout), nn.Linear(1600, self.hidden), nn.ReLU(),
            nn.Linear(self.hidden, 10))

    def fit(self, X, y, X_val=None, y_val=None, progress=None):
        torch.manual_seed(self.seed)
        self.net = self._net().to(DEVICE)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        lossf = nn.CrossEntropyLoss()
        X, y = torch.from_numpy(X), torch.from_numpy(y).long()
        self.history, best, wait, state = [], 1e9, 0, None
        for ep in range(self.epochs):
            self.net.train()
            total = correct = 0
            for i in torch.randperm(len(X)).split(self.batch):
                xb, yb = X[i].to(DEVICE), y[i].to(DEVICE)
                if self.augment: xb = shift_rotate(xb)
                out = self.net(xb); loss = lossf(out, yb)
                opt.zero_grad(); loss.backward(); opt.step()
                total += loss.item() * len(i); correct += (out.argmax(1) == yb).sum().item()
            row = dict(epoch=ep + 1, train_loss=total / len(X), train_acc=correct / len(X))
            if X_val is not None:
                logits = self._logits(X_val)
                row["val_loss"] = lossf(logits, torch.from_numpy(y_val).long()).item()
                row["val_acc"] = (logits.argmax(1).numpy() == y_val).mean()
                if row["val_loss"] < best:
                    best, wait, state = row["val_loss"], 0, copy.deepcopy(self.net.state_dict())
                else:
                    wait += 1
            self.history.append(row)
            if progress: progress((ep + 1) / self.epochs)
            if wait >= (5 if self.augment else 3): break                      # early stopping: avoids overfitting
        if state: self.net.load_state_dict(state)
        return self

    def _logits(self, X):
        self.net.eval()
        with torch.no_grad():
            return torch.cat([self.net(b.to(DEVICE)).cpu() for b in torch.from_numpy(X).split(1000)])

    def decision_function(self, X): return self._logits(X).numpy()
    def predict_proba(self, X): return self._logits(X).softmax(1).numpy()
    def predict(self, X): return self._logits(X).argmax(1).numpy()

