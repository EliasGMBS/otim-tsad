"""Baselines de uma feature sobre as janelas (confere a cadeia inteira).
Uso (da raiz do repo): python -m diag.sanity [data/deadcells]"""
import sys
import numpy as np
from src.evaluate import load_split, evaluate

d = load_split(sys.argv[1] if len(sys.argv) > 1 else "data/deadcells")
fn = d["feature_names"]
for f, sgn in [("frac_no_cluster", 1), ("e_wmean", -1), ("weta2_wmean", -1), ("eratio_wmean", -1)]:
    j = fn.index(f); s = sgn * d["X_test"][:, j]
    thr = np.quantile(sgn * d["X_val"][:, j], 0.99)
    m = evaluate(s, s > thr, d["y_state"], d["clean"], d["periods"], step=d["step"])
    print(f"{f:16s} FA {m['fa_rate']:.3f} | det {m['det_rate']:.3f} | períodos {m['detected']}/{m['n_periods']} "
          f"| lat(ev) {m['latency_ev']} | MCC {m['mcc']:.3f} | AUC {m['auc_roc']:.3f}")
