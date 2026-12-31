"""STEP 2 - PREPROCESSING: compare scaled, binary and deskewed images.
Run the whole file, or one "# %%" cell at a time in VS Code."""

# %% look at each preprocessing step (the code is in ml/preprocessing.py)
import matplotlib.pyplot as plt
from ml import data, preprocessing
d = data.load()
x = d["X_train"][7:8]
for i, name in enumerate(["Scaled 0-1 (used)", "Binary (1 bit)", "Deskewed"]):
    plt.subplot(1, 3, i + 1); plt.imshow(preprocessing.STEPS[name](x).reshape(28, 28), cmap="gray"); plt.title(name); plt.axis("off")
plt.show()
