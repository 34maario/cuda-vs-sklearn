"""Checks the gradients of mlp_numpy.py: moves each weight a little and looks at the loss."""
import sys

import numpy as np

from mlp_numpy import backward, cross_entropy, forward, init_params

H = 1e-6

rng = np.random.default_rng(1)
X = rng.normal(size=(5, 4))
y = np.array([0, 1, 1, 0, 1])
params = init_params(4, 3, 2, seed=1, dtype=np.float64)  # float64: H is too small for float32

grads = backward(params, X, y, *forward(params, X))

ok = True
for name, p, g in zip(["W1", "b1", "W2", "b2"], params, grads):
    numeric = np.zeros_like(p)
    for i in np.ndindex(p.shape):
        old = p[i]
        p[i] = old + H
        loss_up = cross_entropy(forward(params, X)[2], y)
        p[i] = old - H
        loss_down = cross_entropy(forward(params, X)[2], y)
        p[i] = old
        numeric[i] = (loss_up - loss_down) / (2 * H)
    error = np.abs(numeric - g).max()
    ok = ok and error < 1e-7
    print(f"{name}: largest gradient = {np.abs(g).max():.4f}, largest error = {error:.1e}")

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
