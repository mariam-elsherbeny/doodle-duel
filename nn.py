"""Neural network from scratch: input -> ReLU hidden layer -> softmax."""
import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # avoids overflow, same result
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def init(n_in, n_hidden, n_out, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),  # He init for ReLU
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }


def forward(p, X):
    h = np.maximum(0, X @ p["W1"] + p["b1"])
    return h, softmax(h @ p["W2"] + p["b2"])


def loss_and_grads(p, X, y, l2=1e-4):
    n = len(X)
    h, probs = forward(p, X)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()  # cross-entropy
    loss += 0.5 * l2 * ((p["W1"] ** 2).sum() + (p["W2"] ** 2).sum())

    dz = probs.copy()  # gradient of softmax + cross-entropy = probs - one_hot
    dz[np.arange(n), y] -= 1
    dz /= n
    dh = (dz @ p["W2"].T) * (h > 0)  # chain rule through ReLU
    grads = {
        "W2": h.T @ dz + l2 * p["W2"],
        "b2": dz.sum(axis=0),
        "W1": X.T @ dh + l2 * p["W1"],
        "b1": dh.sum(axis=0),
    }
    return loss, grads


def accuracy(p, X, y):
    return (forward(p, X)[1].argmax(axis=1) == y).mean()


def train(p, X, y, X_val, y_val, epochs=15, lr=0.1, batch=64):
    rng = np.random.default_rng(0)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            _, grads = loss_and_grads(p, X[idx], y[idx])
            for k in p:
                p[k] -= lr * grads[k]  # SGD step
        loss, _ = loss_and_grads(p, X_val, y_val)
        print(f"epoch {epoch:2d}  val_loss {loss:.4f}  val_acc {accuracy(p, X_val, y_val):.4f}")
    return p
