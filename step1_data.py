"""STEP 1 - INPUT DATA: load, check and look at MNIST.
Run the whole file, or one "# %%" cell at a time in VS Code."""

# %% load (also checks shapes and that no test image is in the training data)
import numpy as np, matplotlib.pyplot as plt
from ml import data
d = data.load()
for k in ["train", "val", "cal", "test"]:
    print(k, d["X_" + k].shape, "digits:", np.bincount(d["y_" + k]))

# %% show one example of each digit
for i in range(10):
    plt.subplot(2, 5, i + 1); plt.imshow(d["X_train"][d["y_train"] == i][0].reshape(28, 28), cmap="gray"); plt.axis("off")
plt.show()
