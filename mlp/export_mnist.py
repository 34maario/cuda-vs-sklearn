"""Saves all of MNIST and the initial weights, to train in CUDA."""
import os

import config
from data import load_mnist
from mlp_numpy import init_params

FOLDER = os.path.join(os.path.dirname(__file__), "..", "data", "mnist")

os.makedirs(FOLDER, exist_ok=True)
X_train, y_train, X_test, y_test = load_mnist(config.SEED)
n_in, n_out = X_train.shape[1], 10
W1, b1, W2, b2 = init_params(n_in, config.HIDDEN, n_out, config.SEED)

arrays = {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
          "W1": W1, "b1": b1, "W2": W2, "b2": b2}
for name, array in arrays.items():
    array.tofile(os.path.join(FOLDER, f"{name}.bin"))  # float32, and int32 for the labels

with open(os.path.join(FOLDER, "config.txt"), "w") as f:
    f.write(f"{len(y_train)} {len(y_test)} {n_in} {config.HIDDEN} {n_out} "
            f"{config.BATCH} {config.EPOCHS} {config.LR}\n")
print(f"data/mnist: {len(y_train)} train and {len(y_test)} test samples")
