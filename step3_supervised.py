"""STEP 3 - SUPERVISED LEARNING: train one model. Change NAME or PARAMS below.
Run the whole file, or one "# %%" cell at a time in VS Code."""

# %% choose a model. Each one has its own file in ml/models/
import sys
from ml import data, models
NAME = sys.argv[1] if len(sys.argv) > 1 else "RNN: GRU"
PARAMS = None            # None = defaults, or e.g. {"C": 10.0}
N_TRAIN = 10000          # None = all 50,000
print("Models:", list(models.MODELS))

# %% train on training data, score on validation data
d = data.load()
row, extra = models.run(NAME, d, PARAMS, N_TRAIN)
for k, v in row.items(): print(f"{k:14s} {v}")
