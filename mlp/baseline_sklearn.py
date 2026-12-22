import time
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

import config
from data import load_mnist, save_results

# It always stops at max_iter, on purpose.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

X_train, y_train, X_test, y_test = load_mnist(config.SEED)

model = MLPClassifier(
    hidden_layer_sizes=(config.HIDDEN,),
    activation="relu",
    solver="sgd",
    alpha=0,
    batch_size=config.BATCH,
    learning_rate="constant",
    learning_rate_init=config.LR,
    max_iter=config.EPOCHS,
    n_iter_no_change=config.EPOCHS + 1,
    momentum=0,
    early_stopping=False,
    shuffle=False,
    random_state=config.SEED,
)

start = time.perf_counter()
model.fit(X_train, y_train)
seconds = time.perf_counter() - start

acc = model.score(X_test, y_test)
losses = model.loss_curve_
save_results("sklearn", losses, acc, seconds)
print("loss per epoch:", " ".join(f"{l:.4f}" for l in losses))
print(f"sklearn: accuracy = {acc:.4f}, final loss = {losses[-1]:.4f}, time = {seconds:.2f} s")
