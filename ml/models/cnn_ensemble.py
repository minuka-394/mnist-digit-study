"""CNN ensemble (deeper)
What it does : Three deeper CNNs, started differently, and their probabilities are averaged.
Why tried    : Different networks make different mistakes, so the average makes fewer.
Good         : The most accurate model here, on clean and on noisy images.
Bad          : Takes far longer to train; three networks to store and run.
"""
import math
import numpy as np, torch
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def distort(x):
    """Random small rotation, resize, shift and noise (training images only)."""
    n = len(x)
    a = (torch.rand(n) * 2 - 1) * math.radians(12)
    s = 1 + (torch.rand(n) * 2 - 1) * 0.1
    t = (torch.rand(n, 2) * 2 - 1) * (4 / 28)
    c, d = torch.cos(a) * s, torch.sin(a) * s
    m = torch.stack([c, -d, t[:, 0], d, c, t[:, 1]], 1).reshape(n, 2, 3).to(x.device)
    out = nn.functional.grid_sample(x, nn.functional.affine_grid(m, x.shape, align_corners=False), align_corners=False)
    # half of the images also get Gaussian noise of a random strength, so noisy pictures do not confuse the network
    sigma = torch.rand(n, 1, 1, 1) * 0.35 * (torch.rand(n, 1, 1, 1) < 0.5)
    return (out + torch.randn_like(out) * sigma.to(out.device)).clamp(0, 1)

def block(a, b):
    return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]

def network(dropout):
    return nn.Sequential(*block(1, 32), *block(32, 32), nn.MaxPool2d(2), nn.Dropout(0.2),
                         *block(32, 64), *block(64, 64), nn.MaxPool2d(2), nn.Dropout(0.2),
                         nn.Flatten(), nn.Linear(64 * 49, 128, bias=False), nn.BatchNorm1d(128), nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(128, 10))

class Ensemble:
    def __init__(self, members=3, epochs=20, lr=0.01, batch=128, dropout=0.4, seed=42):
        self.members, self.epochs, self.batch, self.seed = int(members), int(epochs), int(batch), int(seed)
        self.lr, self.dropout = float(lr), float(dropout)

    def fit(self, X, y, X_val=None, y_val=None, progress=None):
        T, y = torch.from_numpy(X).reshape(-1, 1, 28, 28), torch.from_numpy(y).long()
        self.net, self.history, self.member_val = nn.ModuleList(), [], []
        for k in range(self.members):
            torch.manual_seed(self.seed + k)
            net = network(self.dropout).to(DEVICE)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=0.01)
            steps = math.ceil(len(T) / self.batch)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, epochs=self.epochs, steps_per_epoch=steps)
            for ep in range(self.epochs):          # the learning rate rises, then falls to almost zero
                net.train(); total = correct = 0
                for i in torch.randperm(len(T)).split(self.batch):
                    xb, yb = distort(T[i].to(DEVICE)), y[i].to(DEVICE)
                    out = net(xb); loss = nn.functional.cross_entropy(out, yb)
                    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                    total += loss.item() * len(i); correct += (out.argmax(1) == yb).sum().item()
                row = dict(epoch=ep + 1, member=k + 1, train_loss=total / len(T), train_acc=correct / len(T))
                if X_val is not None:
                    z = self._one(net, X_val)
                    row["val_loss"] = nn.functional.cross_entropy(z, torch.from_numpy(y_val).long()).item()
                    row["val_acc"] = float((z.argmax(1).numpy() == y_val).mean())
                if k == 0: self.history.append(row)
                print(f"network {k + 1} epoch {ep + 1} val {row.get('val_acc', 0):.4f}", flush=True)
                if progress: progress((k * self.epochs + ep + 1) / (self.members * self.epochs))
            if X_val is not None: self.member_val.append(row["val_acc"])
            self.net.append(net)
        return self

    def _one(self, net, X):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(b.to(DEVICE)).cpu() for b in torch.from_numpy(X).reshape(-1, 1, 28, 28).split(500)])

    def predict_proba(self, X): return sum(self._one(n, X).softmax(1) for n in self.net).numpy() / len(self.net)
    def decision_function(self, X): return np.log(self.predict_proba(X) + 1e-12)
    def predict(self, X): return self.predict_proba(X).argmax(1)

NAME = "CNN ensemble (deeper)"
WEIGHTS = "results/cnn_ensemble.pt"

def load_saved(path=WEIGHTS):
    """The trained ensemble from disk, so nothing has to be trained again."""
    model = Ensemble()
    model.net = nn.ModuleList([network(model.dropout) for _ in range(model.members)])
    model.net.load_state_dict(torch.load(path, map_location=DEVICE))
    model.net.to(DEVICE)
    return model
SPEC = dict(make=lambda **p: Ensemble(**p), pca=False, torch=True,
    p={"epochs": (20, [2, 5, 10, 20]), "members": (3, [1, 3, 5])},
    what="Three deeper CNNs with batch normalisation; their probabilities are averaged.",
    why="Different networks make different mistakes, so the average makes fewer.",
    good="The most accurate model here, on clean and on noisy images.",
    bad="Takes far longer to train; three networks to store and run.")
