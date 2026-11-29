"""Avaliação comum a todos os métodos (contrato da equipe).

    from src.evaluate import evaluate, load_split
    d = load_split("data/deadcells")
    m = evaluate(scores, alarms, d["y_state"], d["clean"], d["periods"], step=d["step"])

Convenções
- Tudo em unidades de janela do conjunto de teste (uma janela por linha de X_test).
- y_state: janela em período de defeito (rótulo de estado do último evento).
- clean: janela de normal limpo (fora dos períodos e a mais de W eventos do fim de um período).
- Janelas que não são nem defeito nem normal limpo (transição) ficam fora de FA, MCC e AUC.
- Sem point adjustment.

Métricas
- fa_rate      : fração de janelas de normal limpo com alarme
- det_rate     : fração de janelas em defeito com alarme
- latency_win  : por período, nº de janelas do início do período até o 1º alarme (None se não detectou)
- latency_ev   : a mesma latência em eventos (offset do 1º índice + latency_win * step)
- detected     : nº de períodos com pelo menos um alarme
- mcc, auc_roc : sobre janelas de normal limpo ∪ defeito (AUC usa o escore contínuo)

CLI:  python -m src.evaluate --data data/deadcells --run runs/<nome>
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def load_split(data_dir: str) -> dict:
    z = np.load(os.path.join(data_dir, "windows.npz"), allow_pickle=False)
    with open(os.path.join(data_dir, "periods.json")) as fh:
        pj = json.load(fh)
    periods = [p for p in pj["periods"] if p["win_start"] is not None]
    return {
        "X_train": z["X_train"], "X_val": z["X_val"], "X_test": z["X_test"],
        "feature_names": list(z["feature_names"]),
        "y_state": z["y_state_test"].astype(bool), "clean": z["clean_test"].astype(bool),
        "periods": periods, "step": pj["params"]["step"], "W": pj["params"]["W"],
        "last_event_test": z["last_event_test"], "eventNumber_last_test": z["eventNumber_last_test"],
    }


def _mcc(y, p) -> float:
    tp = float(np.sum(y & p)); tn = float(np.sum(~y & ~p))
    fp = float(np.sum(~y & p)); fn = float(np.sum(y & ~p))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den > 0 else 0.0


def _auc(y, s) -> float:
    """AUC-ROC via estatística de Mann-Whitney (com empates)."""
    from scipy.stats import rankdata
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def evaluate(scores, alarms, y_state, clean_mask, periods, step: int = 10) -> dict:
    s = np.asarray(scores, dtype="float64")
    a = np.asarray(alarms).astype(bool)
    y = np.asarray(y_state).astype(bool)
    c = np.asarray(clean_mask).astype(bool)
    if not (len(s) == len(a) == len(y) == len(c)):
        raise ValueError(f"tamanhos diferentes: scores {len(s)}, alarms {len(a)}, y {len(y)}, clean {len(c)}")
    if np.any(y & c):
        raise ValueError("clean_mask e y_state se sobrepõem")

    lat_w, lat_e = [], []
    for p in periods:
        w0, w1 = p["win_start"], p["win_end"]
        hit = np.flatnonzero(a[w0:w1])
        if len(hit):
            lat_w.append(int(hit[0]))
            lat_e.append(int(p.get("offset_events") or 0) + int(hit[0]) * step)
        else:
            lat_w.append(None); lat_e.append(None)

    ev = y | c
    ok = ev & np.isfinite(s)
    return {
        "fa_rate": float(a[c].mean()) if c.any() else float("nan"),
        "det_rate": float(a[y].mean()) if y.any() else float("nan"),
        "detected": int(sum(l is not None for l in lat_w)),
        "n_periods": len(periods),
        "latency_win": lat_w,
        "latency_ev": lat_e,
        "mcc": _mcc(y[ev], a[ev]),
        "auc_roc": _auc(y[ok], s[ok]),
        "n_clean": int(c.sum()), "n_defect": int(y.sum()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="pasta com windows.npz e periods.json")
    ap.add_argument("--run", required=True, help="pasta com scores_test.npy e alarms_test.npy")
    a = ap.parse_args(argv)
    d = load_split(a.data)
    s = np.load(os.path.join(a.run, "scores_test.npy"))
    al = np.load(os.path.join(a.run, "alarms_test.npy"))
    m = evaluate(s, al, d["y_state"], d["clean"], d["periods"], step=d["step"])
    with open(os.path.join(a.run, "metrics.json"), "w") as fh:
        json.dump(m, fh, indent=1)
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
