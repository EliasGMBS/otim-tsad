"""Mesmos métodos estatísticos em três representações (definição no DECISOES.md, 01/12).

    python -m src.representation_compare      # -> results/representation_compare.csv

evento          10 features por evento (9 médias sobre os clusters + n_clusters), avaliado por evento
escore_agregado escore por evento suavizado por média móvel causal de W eventos, avaliado por evento
janela          20 features de janela no espaço do AE, avaliado por janela

Métodos: PCA (T², SPE) e ICA (I²). Limiar no quantil 0,99 da validação. Sem point adjustment.
"""
from __future__ import annotations

import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import FastICA

from scripts.build_windows import state_from_events
from src.baselines import event_split, pca_fit, pca_stats
from src.evaluate import evaluate, load_split
from src.losses import fit_scaler, model_space

ROOT = Path(__file__).resolve().parents[1]
VARS = ["e", "et", "eta", "phi", "reta", "rphi", "rhad", "eratio", "weta2"]
EV_FEATS = [f"{v}_mean" for v in VARS] + ["n_clusters"]
Q, VAR_TARGET, SEED = 0.99, 0.95, 0


def git_version() -> dict:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "src"))}


def scores(Z: dict, k_target=VAR_TARGET) -> dict:
    """PCA (T², SPE) e ICA (I²) ajustados no treino; devolve escores de val e test e o k."""
    P, lam, k, var = pca_fit(Z["train"], k_target)
    out = {"k": k, "var": var}
    for s in ("val", "test"):
        spe, t2 = pca_stats(Z[s], P, lam)
        out[f"pca_t2_{s}"], out[f"pca_spe_{s}"] = t2, spe
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ica = FastICA(n_components=k, whiten="unit-variance", random_state=SEED, max_iter=1000).fit(Z["train"])
    for s in ("val", "test"):
        out[f"ica_i2_{s}"] = (ica.transform(Z[s]) ** 2).sum(1)
    return out


def causal_mean(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(0, i - w)
    return (c[i] - c[lo]) / (i - lo)


def event_level(d) -> tuple[dict, dict]:
    ev = event_split(ROOT / "data" / "deadcells" / "events.csv")
    W, gap = d["W"], json.load(open(ROOT / "data" / "deadcells" / "periods.json"))["params"]["gap"]
    tr = ev["train"][EV_FEATS].to_numpy(float)
    mu, sd = np.nanmean(tr, 0), np.nanstd(tr, 0)
    Z = {s: np.nan_to_num((ev[s][EV_FEATS].to_numpy(float) - mu) / sd, nan=0.0) for s in ("train", "val", "test")}

    pert = np.load(ROOT / "data" / "deadcells" / "perturbed_events.npy")
    state, periods = state_from_events(ev["test"].eventNumber.isin(pert).to_numpy(), gap)
    after = np.zeros(len(state), bool)
    for _, e in periods:
        after[e:e + W] = True
    lab = {"y": state, "clean": ~state & ~after,
           "periods": [{"win_start": s, "win_end": e, "offset_events": 0} for s, e in periods]}
    return scores(Z), lab, W


def main():
    d = load_split(str(ROOT / "data" / "deadcells"))
    ver, rows = git_version(), []

    def add(rep, method, s_val, s_test, y, clean, periods, step, k):
        tau = float(np.quantile(s_val, Q))
        m = evaluate(s_test, s_test > tau, y, clean, periods, step=step)
        rows.append({"representation": rep, "method": method, "k": k, "fa_rate": m["fa_rate"],
                     "det_rate": m["det_rate"], "mcc": m["mcc"], "auc_roc": m["auc_roc"],
                     "detected": m["detected"], **{f"lat_ev_p{i}": v for i, v in enumerate(m["latency_ev"])}, **ver})

    # evento e escore agregado
    se, lab, W = event_level(d)
    for meth in ("pca_t2", "pca_spe", "ica_i2"):
        add("evento", meth, se[f"{meth}_val"], se[f"{meth}_test"], lab["y"], lab["clean"], lab["periods"], 1, se["k"])
        add("escore_agregado", meth, causal_mean(se[f"{meth}_val"], W), causal_mean(se[f"{meth}_test"], W),
            lab["y"], lab["clean"], lab["periods"], 1, se["k"])

    # janela
    names = d["feature_names"]
    mu, sd = fit_scaler(d["X_train"], names)
    Zw = {s: (model_space(d[f"X_{s}"], names) - mu) / sd for s in ("train", "val", "test")}
    sw = scores(Zw)
    for meth in ("pca_t2", "pca_spe", "ica_i2"):
        add("janela", meth, sw[f"{meth}_val"], sw[f"{meth}_test"], d["y_state"], d["clean"], d["periods"],
            d["step"], sw["k"])

    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "representation_compare.csv", index=False, float_format="%.6g")
    show = df[["representation", "method", "k", "fa_rate", "det_rate", "mcc", "auc_roc", "detected"]]
    print(show.round(3).to_string(index=False))
    print("\ngravado em results/representation_compare.csv")


if __name__ == "__main__":
    main()
