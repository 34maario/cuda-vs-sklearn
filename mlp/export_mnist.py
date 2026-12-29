"""Saves all of MNIST and the initial weights, to train in CUDA."""
import os

import config
from data import load_mnist, save_problem
from mlp_numpy import init_params

FOLDER = os.path.join(os.path.dirname(__file__), "..", "data", "mnist")

X_train, y_train, X_test, y_test = load_mnist(config.SEED)
params = init_params(784, config.HIDDEN, 10, config.SEED)
save_problem(FOLDER, X_train, y_train, X_test, y_test, params, config.BATCH, config.EPOCHS, config.LR)
print(f"data/mnist: {len(y_train)} train and {len(y_test)} test samples")
