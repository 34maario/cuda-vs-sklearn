"""Saves two batches, the initial weights and the NumPy results of one training step, to check CUDA."""
import os

import numpy as np

import config
from data import load_mnist
from mlp_numpy import backward, cross_entropy, forward, init_params, sgd_step

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def save_case(name, params, X, y):
    folder = os.path.join(DATA, name)
    os.makedirs(folder, exist_ok=True)
    names = ["W1", "b1", "W2", "b2"]
    new = [p.copy() for p in params]  # sgd_step changes them in place

    z1, a1, probs = forward(new, X)
    loss = np.array([cross_entropy(probs, y)])
    grads = backward(new, X, y, z1, a1, probs)
    sgd_step(new, grads, config.LR)

    arrays = {"X": X, "z1": z1, "a1": a1, "probs": probs, "loss": loss}
    for key, before, grad, after in zip(names, params, grads, new):
        arrays[key] = before
        arrays["d" + key] = grad
        arrays[key + "_new"] = after
    for key, array in arrays.items():
        array.astype(np.float32).tofile(os.path.join(folder, f"{key}.bin"))  # row by row
    y.astype(np.int32).tofile(os.path.join(folder, "y.bin"))

    with open(os.path.join(folder, "config.txt"), "w") as f:
        f.write(f"{len(y)} {params[0].shape[0]} {params[0].shape[1]} {params[2].shape[1]} {config.LR}\n")
    print(f"data/{name}: {len(y)} samples, loss = {loss[0]:.6f}")


if __name__ == "__main__":
    X, y, _, _ = load_mnist(config.SEED)
    params = init_params(784, config.HIDDEN, 10, config.SEED)

    last = len(y) // config.BATCH * config.BATCH  # the last batch is smaller
    save_case("first_batch", params, X[:config.BATCH], y[:config.BATCH])
    save_case("last_batch", params, X[last:], y[last:])
