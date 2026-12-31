"""Trains DeepHit of pycox with three causes 25 times: train_causes.py DATA EPOCHS [--val] prints one line of JSON for each network."""
import json, sys

import numpy as np
import pandas as pd
import torch
import torchtuples as tt
from pycox.evaluation import EvalSurv
from pycox.models import DeepHit
from pycox.preprocessing.label_transforms import LabTransDiscreteTime

import common

torch.set_num_threads(1)
directory, epochs, val = sys.argv[1], int(sys.argv[2]), "--val" in sys.argv


class Net(tt.practical.MLPVanilla):
    def forward(self, people):
        return super().forward(people).view(len(people), 3, -1)


x, t, e = common.read("flchain", directory)
cause = common.causes(directory)
for run in range(25):
    np.random.seed(run)
    torch.manual_seed(run)
    train, look, test = common.split("flchain", x, t, run % 5)
    look = look if val else test
    z = common.features("flchain", x, train)
    transform = LabTransDiscreteTime(25, "quantiles")
    idx, _ = transform.fit_transform(t[train], e[train])
    net = Net(z.shape[1], [32, 32], 3 * len(transform.cuts), batch_norm=True, dropout=0.1)
    model = DeepHit(net, tt.optim.Adam(0.01), alpha=0.2, sigma=0.1, duration_index=transform.cuts)
    model.fit(z[train], (idx, cause[train]), 256, epochs, verbose=False)
    cif = model.predict_cif(z[look])
    scores = [EvalSurv(pd.DataFrame(1 - cif[c], transform.cuts), t[look], (cause[look] == c + 1).astype("int32")).concordance_td() for c in range(3)]
    print(json.dumps({"study": "flchain", "method": "CAUSES", "seed": run, "epochs": epochs, "part": "val" if val else "test", "concordance": scores}), flush=True)
