"""Saves a batch, the initial weights and the NumPy results, to check the CUDA forward."""
import os

import numpy as np

import config
from data import load_mnist
from mlp_numpy import cross_entropy, forward, init_params

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def save_case(name, params, X, y):
    folder = os.path.join(DATA, name)
    os.makedirs(folder, exist_ok=True)

    z1, a1, probs = forward(params, X)
    loss = np.array([cross_entropy(probs, y)])
    W1, b1, W2, b2 = params
    arrays = {"X": X, "W1": W1, "b1": b1, "W2": W2, "b2": b2,
              "z1": z1, "a1": a1, "probs": probs, "loss": loss}
    for key, array in arrays.items():
        array.astype(np.float32).tofile(os.path.join(folder, f"{key}.bin"))  # row by row
    y.astype(np.int32).tofile(os.path.join(folder, "y.bin"))

    with open(os.path.join(folder, "sizes.txt"), "w") as f:
        f.write(f"{len(y)} {W1.shape[0]} {W1.shape[1]} {W2.shape[1]}\n")
    print(f"data/{name}: {len(y)} samples, loss = {loss[0]:.6f}")


if __name__ == "__main__":
    X, y, _, _ = load_mnist(config.SEED)
    params = init_params(784, config.HIDDEN, 10, config.SEED)

    last = len(y) // config.BATCH * config.BATCH  # the last batch is smaller
    save_case("forward_first", params, X[:config.BATCH], y[:config.BATCH])
    save_case("forward_last", params, X[last:], y[last:])
