import csv
import os

import numpy as np

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def load_mnist(seed=0):
    """60000 train and 10000 test images, float32 in [0, 1]. Train is shuffled once."""
    from sklearn.datasets import fetch_openml

    X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True)
    X = (X / 255).astype(np.float32, order="C")  # row by row, as CUDA will read it
    y = y.astype(np.int32)

    order = np.random.default_rng(seed).permutation(60000)
    return X[:60000][order], y[:60000][order], X[60000:], y[60000:]


def make_synthetic(n, n_features, n_classes, seed=0):
    """Random data, only to measure times."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, n_features), dtype=np.float32)
    y = rng.integers(0, n_classes, n, dtype=np.int32)
    return X, y


def save_results(name, losses, accuracy, seconds):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{name}_loss.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss"])
        for epoch, loss in enumerate(losses, start=1):
            writer.writerow([epoch, f"{loss:.6f}"])
    with open(os.path.join(RESULTS, f"{name}_summary.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["accuracy", "final_loss", "seconds"])
        writer.writerow([f"{accuracy:.4f}", f"{losses[-1]:.6f}", f"{seconds:.3f}"])
