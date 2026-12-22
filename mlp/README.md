# MLP

CUDA version of scikit-learn's `MLPClassifier`, by Mario González.

One hidden layer with ReLU, softmax with cross-entropy, and mini-batch SGD, all in float32.

| File | Content |
|---|---|
| `config.py` | settings shared by all versions |
| `data.py` | loads MNIST, makes synthetic data and saves results |
| `mlp_numpy.py` | reference in NumPy, used to check the CUDA version |
| `test_numpy.py` | checks the gradients of the reference |
| `baseline_sklearn.py` | trains `MLPClassifier` with the same settings |

```bash
python mlp/test_numpy.py
python mlp/mlp_numpy.py
python mlp/baseline_sklearn.py
```

*The CUDA version is work in progress.*
