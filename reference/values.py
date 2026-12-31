"""Losses, gradients, labels, curves and scores of pycox for small random inputs, as JSON for the Java tests."""
import json, sys

import numpy as np
import pandas as pd
import torch
import torchtuples as tt
from pycox.evaluation import EvalSurv
from pycox.models import BCESurv, CoxPH, DeepHit, DeepHitSingle, LogisticHazard, MTLR, PCHazard, PMF, loss
from pycox.models.data import pair_rank_mat
from pycox.preprocessing.label_transforms import LabTransDiscreteTime, LabTransPCHazard

import common

rng = np.random.default_rng(1)
n, m = 64, 12
out = {"n": n, "m": m}
flat = lambda a: np.asarray(a, dtype="float64").ravel().tolist()
idx = rng.integers(0, m, n)
events = (rng.random(n) < 0.6).astype("float32")
frac = rng.random(n).astype("float32")
phi = rng.normal(0, 2, (n, m)).astype("float32")
out |= {"idx": idx.tolist(), "events": flat(events), "frac": flat(frac), "phi": flat(phi)}
ti, te, tf = torch.tensor(idx), torch.tensor(events).double(), torch.tensor(frac).double()
rank = torch.tensor(pair_rank_mat(idx, events)).double()


torch.set_default_dtype(torch.float64)


def record(name, function, *inputs):
    leaves = [torch.tensor(i, dtype=torch.float64, requires_grad=True) for i in inputs]  # float32 loses digits where little is left
    value = function(*leaves)
    value.backward()
    out[name] = {"loss": value.item(), "gradients": [flat(l.grad) for l in leaves]}


record("LOGISTIC_HAZARD", lambda p: loss.nll_logistic_hazard(p, ti, te), phi)
record("PMF", lambda p: loss.nll_pmf(p, ti, te), phi)
record("MTLR", lambda p: loss.nll_mtlr(p, ti, te), phi)
record("BCE_SURV", lambda p: loss.bce_surv_loss(p, ti, te), phi)
record("PC_HAZARD", lambda p: loss.nll_pc_hazard_loss(p, ti, te, tf), phi)
record("DEEP_HIT", lambda p: loss.DeepHitSingleLoss(0.2, 0.1)(p, ti, te, rank), phi)
causes = rng.integers(1, 4, n) * (events > 0)
out["causes"] = causes.tolist()
tc, by_cause = torch.tensor(causes).long(), phi.reshape(n, 3, m // 3)  # the same numbers, for three causes and four pieces
out["idxOfFour"] = (idx % 4).tolist()
t4 = torch.tensor(idx % 4)
rank4 = torch.tensor(pair_rank_mat(idx % 4, causes)).double()
record("CAUSES", lambda p: loss.DeepHitLoss(0.2, 0.1)(p, t4, tc, rank4), by_cause)
g, h = phi[:, 0], phi[:, 1]
out["durations"] = flat(rng.permutation(n))
record("COX_PH", lambda p: loss.cox_ph_loss(p, torch.tensor(out["durations"]), te), g)
record("COX_CC", lambda a, b: loss.cox_cc_loss_single_ctrl(a, b), g, h)

torch.set_default_dtype(torch.float32)
# curves: the "network" only hands on what it gets
class Same(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1))  # an optimiser wants one

    def forward(self, given):
        return given


same = Same()
index = np.cumsum(rng.random(m + 1)).astype("float64")
index[0] = 0
out["index"] = flat(index)
curves = {}
for name, model in [("LOGISTIC_HAZARD", LogisticHazard), ("PMF", PMF), ("MTLR", MTLR), ("BCE_SURV", BCESurv), ("DEEP_HIT", DeepHitSingle)]:
    curves[name] = flat(model(same, duration_index=index[:m]).interpolate(10).predict_surv_df(phi).values)
pc = PCHazard(same, duration_index=index)
pc._check_out_features = lambda *a: None
pc.sub = 10
frame = pc.predict_surv_df(phi)
curves["PC_HAZARD"] = flat(frame.values)
curves["CAUSES"] = flat(1 - DeepHit(same).predict_cif(by_cause))  # cause, time, person
out["curves"] = curves
out["grid"] = flat(LogisticHazard(same, duration_index=index[:m]).interpolate(10).predict_surv_df(phi).index)
out["gridPc"] = flat(frame.index)

# scores, with many equal times
k = 150
t = rng.integers(1, 60, k).astype("float32")
e = (rng.random(k) < 0.6).astype("int32")
steps = np.unique(np.r_[0, rng.integers(1, 60, 30)]).astype("float32")
s = np.sort(rng.random((len(steps), k)).round(2), axis=0)[::-1].astype("float32").copy()  # rounded: equal chances too
ev = EvalSurv(pd.DataFrame(s, steps), t, e, censor_surv="km")
grid = np.linspace(t.min(), t.max(), 101)
out["scores"] = {"t": flat(t), "e": e.tolist(), "steps": flat(steps), "surv": flat(s), "concordance": ev.concordance_td(),
                 "brier": flat(ev.brier_score(grid)), "integrated": ev.integrated_brier_score(grid), "surprise": flat(ev.nbll(grid)), "integratedSurprise": ev.integrated_nbll(grid)}

# the baseline of Cox, with g as the answers for k patients
cox = CoxPH(same)
g = rng.normal(0, 1, (k, 1)).astype("float32")
order = np.argsort(t, kind="stable")
cox.compute_baseline_hazards(g[order], (t[order], e[order]))
frame = cox.predict_surv_df(g[:20])
out["baseline"] = {"g": flat(g), "times": flat(frame.index), "surv": flat(frame.values)}

# labels, on the real patients of the first split
out["labels"] = {}
for study in common.FILES:
    x, t, e = common.read(study, sys.argv[1])
    train, _, test = common.split(study, x, t, 0)
    entry = {"train": train[:20].tolist(), "x": flat(common.features(study, x, train)[test[:5]])}
    for name, transform in [("discrete", LabTransDiscreteTime(25, "quantiles")), ("pieces", LabTransPCHazard(25, "quantiles"))]:
        got = transform.fit_transform(t[train], e[train])
        entry[name] = {"cuts": flat(transform.cuts), "idx": got[0].tolist()[:500], "events": flat(got[1])[:500]}
        if len(got) == 3:
            entry[name]["frac"] = flat(got[2])[:500]
    out["labels"][study] = entry
json.dump(out, open(sys.argv[2], "w"))
