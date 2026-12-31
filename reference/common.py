"""What both reference scripts share. Needs pycox 0.3.0, see README.md in this directory."""
import sys, warnings
from pathlib import Path

import h5py
import numpy as np

warnings.filterwarnings("ignore")
FILES = {"support": "support_train_test.h5", "metabric": "metabric_IHC4_clinical_train_test.h5"}
SIZES = {"support": (5632, 1466), "metabric": (1280, 243)}  # training, validation; the rest is for the test


def read(study, directory):
    with h5py.File(Path(directory) / FILES[study]) as f:
        x, t, e = (np.concatenate([f["train"][k][:], f["test"][k][:]]) for k in "xte")
    return x.astype("float32"), t.astype("float32"), e.astype("int32")


def shuffled(n, seed):
    """The same shuffle as Study.shuffled in Java."""
    order, state, mask = list(range(n)), seed, (1 << 64) - 1
    for i in range(n - 1, 0, -1):
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        j = (state >> 33) % (i + 1)
        order[i], order[j] = order[j], order[i]
    return np.array(order)


def features(study, x, train):
    """Numbers are standardised with the training patients, groups become columns of 0 and 1."""
    numbers = [0, 2, 7, 8, 9, 10, 11, 12, 13] if study == "support" else [0, 1, 2, 3, 8]
    flags = [1, 4, 5] if study == "support" else [4, 5, 6, 7]
    groups = [(3, 6), (6, 3)] if study == "support" else []
    x64 = x.astype("float64")
    columns = [(x64[:, i] - x64[train, i].mean()) / x64[train, i].std() for i in numbers]
    columns += [x64[:, i] for i in flags]
    columns += [(x64[:, i] == value) * 1.0 for i, count in groups for value in range(count)]
    return np.stack(columns, 1).astype("float32")


def split(study, x, t, seed):
    order = shuffled(len(t), seed)
    a, b = SIZES[study]
    return order[:a], order[a:a + b], order[a + b:]
