import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

import config
from data import load_mnist, median_time, save_results

# It always stops at max_iter, on purpose.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def make_model(hidden, batch, lr, epochs):
    """MLPClassifier with the same algorithm as the NumPy and CUDA versions."""
    return MLPClassifier(
        hidden_layer_sizes=(hidden,),
        activation="relu",
        solver="sgd",
        alpha=0,
        batch_size=batch,
        learning_rate="constant",
        learning_rate_init=lr,
        max_iter=epochs,
        n_iter_no_change=epochs + 1,
        momentum=0,
        early_stopping=False,
        shuffle=False,
        random_state=config.SEED,
    )


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist(config.SEED)

    def run():
        return make_model(config.HIDDEN, config.BATCH, config.LR, config.EPOCHS).fit(X_train, y_train)

    model, seconds = median_time(run)

    acc = model.score(X_test, y_test)
    losses = model.loss_curve_
    save_results("sklearn", losses, acc, seconds)
    print("loss per epoch:", " ".join(f"{l:.4f}" for l in losses))
    print(f"sklearn: accuracy = {acc:.4f}, final loss = {losses[-1]:.4f}, median time = {seconds:.2f} s")
