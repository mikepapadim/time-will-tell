"""Trains each method of pycox 25 times: train.py DATA STUDY EPOCHS METHOD... prints one line of JSON for each network."""
import json, sys, time

import numpy as np
import torch
import torchtuples as tt
from pycox import models
from pycox.evaluation import EvalSurv
from pycox.models.cox_time import MLPVanillaCoxTime

import common

torch.set_num_threads(1)
directory, study, epochs, names = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
part = "val" if names[0] == "--val" else "test"
names = [n for n in names if n != "--val"]
KINDS = {"LOGISTIC_HAZARD": models.LogisticHazard, "PMF": models.PMF, "MTLR": models.MTLR, "BCE_SURV": models.BCESurv,
         "DEEP_HIT": models.DeepHitSingle, "PC_HAZARD": models.PCHazard, "COX_PH": models.CoxPH, "COX_CC": models.CoxCC, "COX_TIME": models.CoxTime}
x, t, e = common.read(study, directory)
for name in names:
    kind = KINDS[name]
    for run in range(25):  # five splits, and five networks for each; the first five runs have another split each
        seed = run % 5
        np.random.seed(run)
        torch.manual_seed(run)
        train, val, test = common.split(study, x, t, seed)
        z = common.features(study, x, train)
        look = val if part == "val" else test
        width = dict(num_nodes=[32, 32], batch_norm=True, dropout=0.1)
        target, extra = (t[train], e[train]), {}
        if name in ("COX_PH", "COX_CC"):
            net = tt.practical.MLPVanilla(z.shape[1], out_features=1, output_bias=False, **width)
        elif name == "COX_TIME":
            transform = kind.label_transform()
            target = transform.fit_transform(*target)
            net, extra = MLPVanillaCoxTime(z.shape[1], **width), {"labtrans": transform}
        else:
            transform = kind.label_transform(25, "quantiles")
            target = transform.fit_transform(*target)
            net, extra = tt.practical.MLPVanilla(z.shape[1], out_features=transform.out_features, **width), {"duration_index": transform.cuts}
        if name == "DEEP_HIT":
            extra |= {"alpha": 0.2, "sigma": 0.1}
        model = kind(net, tt.optim.Adam(0.01), **extra)
        begin = time.time()
        model.fit(z[train], target, 256, epochs, verbose=False)
        seconds = time.time() - begin
        if name.startswith("COX"):
            model.compute_baseline_hazards()
        elif name == "PC_HAZARD":
            model.sub = 10
        curves = (model if name.startswith("COX") or name == "PC_HAZARD" else model.interpolate(10)).predict_surv_df(z[look])
        ev = EvalSurv(curves, t[look], e[look], censor_surv="km")
        grid = np.linspace(t[look].min(), t[look].max(), 101)
        print(json.dumps({"study": study, "method": name, "seed": run, "epochs": epochs, "part": part, "concordance": ev.concordance_td(),
                          "brier": ev.integrated_brier_score(grid), "seconds": round(seconds, 2)}), flush=True)
