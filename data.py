"""Downloads only the first N drawings of each Quick, Draw! category."""
import os
import urllib.request
import numpy as np

KNOWN = ["cat", "house", "tree", "fish", "car", "star", "apple", "bicycle", "clock", "flower"]
UNKNOWN = ["airplane", "guitar", "snake"]  # never trained on: tests "I don't know"
# examples of "something else", so the model can learn to say it doesn't know
OTHER = ["banana", "book", "chair", "cloud", "cup", "door", "eye", "hat",
         "key", "ladder", "moon", "pizza", "shoe", "umbrella", "sock"]
URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"


def load(name, n=6000):
    os.makedirs("data", exist_ok=True)
    path = f"data/{name}.npy"
    if not os.path.exists(path):
        print("downloading", name)
        with urllib.request.urlopen(URL.format(name)) as r:
            np.lib.format.read_magic(r)
            np.lib.format.read_array_header_1_0(r)
            np.save(path, np.frombuffer(r.read(n * 784), np.uint8).reshape(n, 784))
    return np.load(path).astype(np.float32) / 255


def splits():
    sets = [load(name) for name in KNOWN]
    other = np.concatenate([load(name, 400) for name in OTHER])
    sets.append(other[np.random.default_rng(0).permutation(len(other))])
    parts = [[], [], []]
    for label, x in enumerate(sets):
        for part, chunk in zip(parts, (x[:4500], x[4500:5250], x[5250:])):
            part.append((chunk, np.full(len(chunk), label)))
    return [tuple(np.concatenate(a) for a in zip(*p)) for p in parts]
