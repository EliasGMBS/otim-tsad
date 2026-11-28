#!/usr/bin/env python3
"""Monta as janelas de eventos, o split, o rótulo de estado e os períodos de defeito.

Entrada : events.csv (saída de extract_aod.py) e perturbed_events.npy (saída de labels_from_log.py).
Saída   : <out>/windows.npz, <out>/scaler.json, <out>/periods.json, <out>/events_labeled.csv

Features de cada janela (20, na escala física):
  para cada variável v em e, et, eta, phi, reta, rphi, rhad, eratio, weta2:
      v_wmean, v_wstd = média e desvio (ddof=0) de v_mean entre os eventos COM cluster da janela
  frac_no_cluster  = fração de eventos sem cluster na janela
  mean_n_clusters  = número médio de clusters por evento na janela
Janelas com menos de MIN_EV eventos com cluster são descartadas.

Parâmetros fixos (documento de contexto): W=100, passo 10, GAP=300, MIN_EV=50,
split em eventNumber 80000, validação = últimos 10% do treino.

Uso:
  python scripts/build_windows.py --events data/deadcells/events.csv \
      --labels data/deadcells/perturbed_events.npy --out data/deadcells
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

VARS = ["e", "et", "eta", "phi", "reta", "rphi", "rhad", "eratio", "weta2"]
FEATURES = [f"{v}_{s}" for v in VARS for s in ("wmean", "wstd")] + ["frac_no_cluster", "mean_n_clusters"]


# ---------------------------------------------------------------- rótulo de estado
def state_from_events(label: np.ndarray, gap: int):
    """Funde eventos rotulados separados por menos de `gap` eventos em períodos contínuos.
    Retorna (state bool por evento, lista de (inicio, fim_exclusivo) em índice de evento)."""
    idx = np.flatnonzero(label)
    state = np.zeros(len(label), dtype=bool)
    periods = []
    if len(idx) == 0:
        return state, periods
    start = prev = idx[0]
    for i in idx[1:]:
        if i - prev > gap:
            periods.append((int(start), int(prev) + 1))
            start = i
        prev = i
    periods.append((int(start), int(prev) + 1))
    for s, e in periods:
        state[s:e] = True
    return state, periods


# ---------------------------------------------------------------- janelas
def window_features(df: pd.DataFrame, W: int, step: int, min_ev: int):
    """Janelas deslizantes (somas acumuladas, vetorizado). Retorna X, índice do último evento, válidas."""
    n = len(df)
    if n < W:
        return np.empty((0, len(FEATURES))), np.empty(0, dtype=int)
    ends = np.arange(W - 1, n, step)                      # índice do último evento de cada janela
    has = (df["n_clusters"].to_numpy() > 0)

    def wsum(a):
        c = np.concatenate([[0.0], np.cumsum(a, dtype="float64")])
        return c[ends + 1] - c[ends + 1 - W]

    n_valid = wsum(has.astype(float))
    cols = []
    for v in VARS:
        x = df[f"{v}_mean"].to_numpy(dtype="float64")
        ok = has & np.isfinite(x)
        x0 = np.where(ok, x, 0.0)
        k = wsum(ok.astype(float))
        s1, s2 = wsum(x0), wsum(x0 * x0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = s1 / k
            var = np.maximum(s2 / k - m * m, 0.0)
        cols += [m, np.sqrt(var)]
    cols.append(1.0 - n_valid / W)                                   # frac_no_cluster
    cols.append(wsum(df["n_clusters"].to_numpy(dtype="float64")) / W)  # mean_n_clusters
    X = np.column_stack(cols)
    keep = (n_valid >= min_ev) & np.isfinite(X).all(axis=1)
    return X[keep], ends[keep]


# ---------------------------------------------------------------- principal
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--W", type=int, default=100)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--gap", type=int, default=300)
    ap.add_argument("--min-ev", type=int, default=50)
    ap.add_argument("--split", type=int, default=80000)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--keep-uncovered", action="store_true", help="não remove eventos sem cobertura do log")
    a = ap.parse_args(argv)

    df = pd.read_csv(a.events) if a.events.endswith(".csv") else pd.read_parquet(a.events)
    df = df.sort_values("eventNumber").drop_duplicates("eventNumber").reset_index(drop=True)
    pert = np.load(a.labels)
    df["label_event"] = df["eventNumber"].isin(pert)

    # eventos sem cobertura do log (só no arquivo grande) saem de tudo: estado desconhecido
    if "in_small" in df.columns and not a.keep_uncovered:
        unc = ~df["in_small"].astype(bool)
        if unc.any():
            u = df[unc]
            blocos = sorted(set((u.eventNumber // 500 * 500).tolist()))
            print(f"removidos {int(unc.sum())} eventos sem cobertura do log ({len(blocos)} blocos de 500): {blocos}")
            print("  sem cluster nesses eventos: {:.3%} (treino) | {:.3%} (teste)".format(
                (u[u.eventNumber < a.split].n_clusters == 0).mean() if (u.eventNumber < a.split).any() else float("nan"),
                (u[u.eventNumber >= a.split].n_clusters == 0).mean() if (u.eventNumber >= a.split).any() else float("nan")))
            df = df[~unc].reset_index(drop=True)

    tr_all = df[df.eventNumber < a.split].reset_index(drop=True)
    te = df[df.eventNumber >= a.split].reset_index(drop=True)

    # treino só com normais: eventos rotulados antes do corte são removidos (e reportados)
    n_bad = int(tr_all.label_event.sum())
    if n_bad:
        print(f"AVISO: {n_bad} eventos rotulados antes do corte {a.split}; removidos do treino/validação")
        tr_all = tr_all[~tr_all.label_event].reset_index(drop=True)

    n_val = int(round(len(tr_all) * a.val_frac))
    tr, va = tr_all.iloc[: len(tr_all) - n_val].reset_index(drop=True), tr_all.iloc[len(tr_all) - n_val:].reset_index(drop=True)

    # rótulo de estado e normal limpo no teste (em índice de evento)
    state, periods = state_from_events(te.label_event.to_numpy(), a.gap)
    after = np.zeros(len(te), dtype=bool)
    for _, e in periods:
        after[e: e + a.W] = True
    clean_ev = ~state & ~after
    te["state"], te["clean"] = state, clean_ev

    Xtr, _ = window_features(tr, a.W, a.step, a.min_ev)
    Xva, _ = window_features(va, a.W, a.step, a.min_ev)
    Xte, last_te = window_features(te, a.W, a.step, a.min_ev)
    y_state = state[last_te]
    clean = clean_ev[last_te]

    # períodos em unidades de janela do teste
    per_json = []
    for s, e in periods:
        w = np.flatnonzero((last_te >= s) & (last_te < e))
        per_json.append({
            "event_idx_start": s, "event_idx_end": e,
            "eventNumber_start": int(te.eventNumber[s]), "eventNumber_end": int(te.eventNumber[e - 1]),
            "win_start": int(w[0]) if len(w) else None, "win_end": int(w[-1]) + 1 if len(w) else None,
            "offset_events": int(last_te[w[0]] - s) if len(w) else None,
        })

    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(
        os.path.join(a.out, "windows.npz"),
        X_train=Xtr, X_val=Xva, X_test=Xte, feature_names=np.array(FEATURES),
        y_state_test=y_state, clean_test=clean, last_event_test=last_te,
        eventNumber_last_test=te.eventNumber.to_numpy()[last_te],
    )
    scaler = {f: {"mean": float(Xtr[:, j].mean()), "std": float(Xtr[:, j].std())} for j, f in enumerate(FEATURES)}
    with open(os.path.join(a.out, "scaler.json"), "w") as fh:
        json.dump(scaler, fh, indent=1)
    params = {k: getattr(a, k) for k in ("W", "step", "gap", "min_ev", "split", "val_frac")}
    with open(os.path.join(a.out, "periods.json"), "w") as fh:
        json.dump({"params": params, "periods": per_json, "clean_mask_test": clean.tolist()}, fh)
    te_out = te.assign(split="test")
    tr_out = pd.concat([tr.assign(split="train"), va.assign(split="val")]).assign(state=False, clean=False)
    pd.concat([tr_out, te_out]).to_csv(os.path.join(a.out, "events_labeled.csv"), index=False)

    print(f"eventos  | treino {len(tr)} | validação {len(va)} | teste {len(te)} (rotulados: {int(te.label_event.sum())})")
    print(f"janelas  | treino {len(Xtr)} | validação {len(Xva)} | teste {len(Xte)} "
          f"(em defeito: {int(y_state.sum())}, normal limpo: {int(clean.sum())})")
    print("sem cluster | treino {:.3%} | teste normal limpo {:.3%}".format(
        (tr.n_clusters == 0).mean(), (te.n_clusters[clean_ev] == 0).mean()))
    print("períodos de defeito (eventNumber):", [(p["eventNumber_start"], p["eventNumber_end"]) for p in per_json])
    print(f"saída em {a.out}")


if __name__ == "__main__":
    main()
