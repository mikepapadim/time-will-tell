"""What both reference scripts share. Needs pycox 0.3.0, see README.md in this directory."""
import sys, warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
FILES = {"support": "support_train_test.h5", "metabric": "metabric_IHC4_clinical_train_test.h5", "flchain": "flchain.csv",
         "gbsg": "gbsg_cancer_train_test.h5"}
SIZES = {"support": (5632, 1466), "metabric": (1280, 243), "flchain": (4096, 1024), "gbsg": (1536, 256)}  # training, validation; the rest is for the test


def read(study, directory):
    if study == "flchain":  # those whose creatinine was measured, as in pycox; the FLC group is left out, for it follows from kappa and lambda, and so is the year
        d = pd.read_csv(Path(directory) / FILES[study])
        d = d[d.creatinine.notna()]
        x = np.stack([d.age, d.sex == "F", d.kappa, d["lambda"], d.creatinine, d.mgus], 1)
        return x.astype("float32"), d.futime.to_numpy("float32"), d.death.to_numpy("int32")
    with h5py.File(Path(directory) / FILES[study]) as f:
        x, t, e = (np.concatenate([f["train"][k][:], f["test"][k][:]]) for k in "xte")
    return x.astype("float32"), t.astype("float32"), e.astype("int32")


def causes(directory):
    """What the people of FLCHAIN died from: 1 heart and circulation, 2 cancer, 3 something else, 0 alive."""
    d = pd.read_csv(Path(directory) / FILES["flchain"])
    d = d[d.creatinine.notna()]
    return np.where(d.death == 0, 0, d.chapter.map({"Circulatory": 1, "Neoplasms": 2}).fillna(3)).astype("int64")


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
    numbers, flags, groups = {
        "support": ([0, 2, 7, 8, 9, 10, 11, 12, 13], [1, 4, 5], [(3, 6), (6, 3)]),
        "metabric": ([0, 1, 2, 3, 8], [4, 5, 6, 7], []),
        "flchain": ([0, 2, 3, 4], [1, 5], []),
        "gbsg": ([3, 4, 5, 6], [0, 2], [(1, 3)]),
    }[study]
    x64 = x.astype("float64")
    columns = [(x64[:, i] - x64[train, i].mean()) / x64[train, i].std() for i in numbers]
    columns += [x64[:, i] for i in flags]
    columns += [(x64[:, i] == value) * 1.0 for i, count in groups for value in range(count)]
    return np.stack(columns, 1).astype("float32")


def split(study, x, t, seed):
    order = shuffled(len(t), seed)
    a, b = SIZES[study]
    return order[:a], order[a:a + b], order[a + b:]
