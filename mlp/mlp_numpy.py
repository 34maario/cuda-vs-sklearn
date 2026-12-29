import numpy as np

import config
from data import load_mnist, median_time, save_results


def init_params(n_in, n_hidden, n_out, seed=0, dtype=np.float32):
    """Same formula, generator and order as scikit-learn, so the same seed gives the same weights."""
    rng = np.random.RandomState(seed)
    r1 = np.sqrt(6 / (n_in + n_hidden))
    r2 = np.sqrt(6 / (n_hidden + n_out))
    W1 = rng.uniform(-r1, r1, (n_in, n_hidden)).astype(dtype)
    b1 = rng.uniform(-r1, r1, n_hidden).astype(dtype)
    W2 = rng.uniform(-r2, r2, (n_hidden, n_out)).astype(dtype)
    b2 = rng.uniform(-r2, r2, n_out).astype(dtype)
    return [W1, b1, W2, b2]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # avoids overflow in exp
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(params, X):
    W1, b1, W2, b2 = params
    z1 = X @ W1 + b1
    a1 = np.maximum(z1, 0)
    z2 = a1 @ W2 + b2
    return z1, a1, softmax(z2)


def cross_entropy(probs, y):
    p = probs[np.arange(len(y)), y]
    return -np.log(np.maximum(p, np.finfo(p.dtype).eps)).mean()


def backward(params, X, y, z1, a1, probs):
    W2 = params[2]
    m = len(y)

    d2 = probs.copy()
    d2[np.arange(m), y] -= 1  # probability minus correct answer
    d2 /= m
    d1 = (d2 @ W2.T) * (z1 > 0)

    return [X.T @ d1, d1.sum(axis=0), a1.T @ d2, d2.sum(axis=0)]


def sgd_step(params, grads, lr):
    for p, g in zip(params, grads):
        p -= lr * g


def train(params, X, y, batch, lr, epochs):
    """Updates params in place and returns the mean loss of each epoch."""
    losses = []
    for _ in range(epochs):
        total = 0.0
        for start in range(0, len(y), batch):
            Xb, yb = X[start:start + batch], y[start:start + batch]
            z1, a1, probs = forward(params, Xb)
            total += float(cross_entropy(probs, yb)) * len(yb)
            sgd_step(params, backward(params, Xb, yb, z1, a1, probs), lr)
        losses.append(total / len(y))
    return losses


def accuracy(params, X, y):
    return (forward(params, X)[2].argmax(axis=1) == y).mean()


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist(config.SEED)

    def run():
        params = init_params(784, config.HIDDEN, 10, config.SEED)
        losses = train(params, X_train, y_train, config.BATCH, config.LR, config.EPOCHS)
        return params, losses

    (params, losses), seconds = median_time(run)

    acc = accuracy(params, X_test, y_test)
    save_results("numpy", losses, acc, seconds)
    print("loss per epoch:", " ".join(f"{l:.4f}" for l in losses))
    print(f"numpy: accuracy = {acc:.4f}, final loss = {losses[-1]:.4f}, median time = {seconds:.2f} s")
