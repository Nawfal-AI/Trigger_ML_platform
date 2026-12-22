"""Small MLP (16-64-32-32-5) with a NumPy Adam trainer."""
import numpy as np

SIZES = [16, 64, 32, 32, 5]


def forward(params, x):
    for i, (w, b) in enumerate(params):
        x = x @ w + b
        if i < len(params) - 1:
            x = np.maximum(x, 0)
    return x


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train(x, y, epochs=15, lr=3e-3, batch=256, seed=0):
    rng = np.random.default_rng(seed)
    flat = []
    for i, o in zip(SIZES[:-1], SIZES[1:]):
        flat += [rng.normal(0, np.sqrt(2 / i), (i, o)), np.zeros(o)]
    m, v = [0 * p for p in flat], [0 * p for p in flat]
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            j = order[s:s + batch]
            acts = [x[j]]
            for k in range(0, len(flat), 2):
                z = acts[-1] @ flat[k] + flat[k + 1]
                acts.append(z if k == len(flat) - 2 else np.maximum(z, 0))
            d = softmax(acts[-1])
            d[np.arange(len(j)), y[j]] -= 1
            d /= len(j)
            grads = [None] * len(flat)
            for k in range(len(flat) - 2, -1, -2):
                grads[k], grads[k + 1] = acts[k // 2].T @ d, d.sum(0)
                if k:
                    d = (d @ flat[k].T) * (acts[k // 2] > 0)
            step += 1
            for n, g in enumerate(grads):
                m[n] = 0.9 * m[n] + 0.1 * g
                v[n] = 0.999 * v[n] + 0.001 * g * g
                flat[n] -= lr * (m[n] / (1 - 0.9 ** step)) / (
                    np.sqrt(v[n] / (1 - 0.999 ** step)) + 1e-8)
    return [(flat[k], flat[k + 1]) for k in range(0, len(flat), 2)]


def save(params, path):
    np.savez(path, **{f"{n}{i}": p for i, layer in enumerate(params)
                      for n, p in zip("wb", layer)})


def load(path):
    f = np.load(path)
    return [(f[f"w{i}"], f[f"b{i}"]) for i in range(len(f.files) // 2)]
