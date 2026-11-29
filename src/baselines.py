"""Baselines estatísticos, avaliados com o mesmo protocolo do autoencoder.

    python -m src.baselines [--data data/deadcells]

Métodos (definições no DECISOES.md, 29/11):
- feature única na escala física (frac_no_cluster para cima; e_wmean, weta2_wmean, eratio_wmean
  para baixo), limiar = quantil q da validação;
- CUSUM unilateral para baixo no e_wmean (k = 0,125, h = quantil q da validação sem teto,
  teto = 1,2h no teste);
- PCA com SPE e T² no espaço do AE (log nas _wstd + z-score do treino), k componentes com 95% da
  variância do treino; SPE e T² com limiar no quantil q da validação; combinado (SPE ou T²) com
  cada limiar no quantil (1 + q)/2.

Só treino e validação (normais) entram em média, desvio, componentes e limiares. O teste só é medido.
Cada método salva em runs/bl_<nome>/: scores_test.npy, alarms_test.npy, config.yaml e metrics.json.
A tabela vai para results/baselines.csv.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluate import evaluate, load_split
from src.losses import fit_scaler, model_space

ROOT = Path(__file__).resolve().parents[1]
SINGLE = [("frac_no_cluster", +1), ("e_wmean", -1), ("weta2_wmean", -1), ("eratio_wmean", -1)]


def git_version() -> dict:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "src"))}


# ---------------------------------------------------------------- métodos
def single_feature(d, name, sign, q):
    j = d["feature_names"].index(name)
    s_val, s_test = sign * d["X_val"][:, j], sign * d["X_test"][:, j]
    tau = float(np.quantile(s_val, q))
    return s_test, s_test > tau, {"feature": name, "sign": sign, "tau": tau}


def cusum_down(x, k, cap=np.inf):
    """Sₜ = min(cap, max(0, Sₜ₋₁ − xₜ − k)), x já padronizado (queda => S cresce)."""
    s, out = 0.0, np.empty(len(x))
    for t, v in enumerate(x):
        s = min(cap, max(0.0, s - v - k))
        out[t] = s
    return out


def event_split(events_csv, split=80000, val_frac=0.10):
    """Refaz o split por evento exatamente como o build_windows (mesma ordem e mesmos filtros)."""
    df = pd.read_csv(events_csv).sort_values("eventNumber").drop_duplicates("eventNumber")
    if "in_small" in df.columns:
        df = df[df["in_small"].astype(bool)]
    df = df.reset_index(drop=True)
    tr_all = df[df.eventNumber < split].reset_index(drop=True)
    n_val = int(round(len(tr_all) * val_frac))
    return {"train": tr_all.iloc[: len(tr_all) - n_val], "val": tr_all.iloc[len(tr_all) - n_val:],
            "test": df[df.eventNumber >= split].reset_index(drop=True)}


def cusum_events(d, ev, var, k, q, cap_factor):
    """CUSUM por evento (média por evento de `var`), lido no último evento de cada janela de teste.
    Eventos sem cluster não atualizam S. h vem da validação, lido nas posições das janelas."""
    col = f"{var}_mean"
    m, sd = ev["train"][col].mean(), ev["train"][col].std()

    def run(df, cap):
        x = ((df[col] - m) / sd).to_numpy()
        s, out = 0.0, np.empty(len(x))
        for t, v in enumerate(x):
            if np.isfinite(v):
                s = min(cap, max(0.0, s - v - k))
            out[t] = s
        return out

    # posições das janelas na validação: mesmo esquema do build_windows (fim em W-1, passo step)
    W, step = d["W"], d["step"]
    s_val = run(ev["val"], np.inf)[np.arange(W - 1, len(ev["val"]), step)]
    h = float(np.quantile(s_val, q))
    last = d["last_event_test"]
    assert np.array_equal(ev["test"].eventNumber.to_numpy()[last], d["eventNumber_last_test"]), "split diferente"
    s_test = run(ev["test"], cap_factor * h)[last]
    return s_test, s_test > h, {"feature": col, "level": "evento", "k": k, "h": h, "cap": cap_factor * h,
                                "train_mean": float(m), "train_std": float(sd)}


def cusum(d, name, k, q, cap_factor):
    j = d["feature_names"].index(name)
    m, sd = d["X_train"][:, j].mean(), d["X_train"][:, j].std()
    z = lambda X: (X[:, j] - m) / sd
    h = float(np.quantile(cusum_down(z(d["X_val"]), k), q))
    s_test = cusum_down(z(d["X_test"]), k, cap=cap_factor * h)
    return s_test, s_test > h, {"feature": name, "k": k, "h": h, "cap": cap_factor * h,
                                "train_mean": float(m), "train_std": float(sd)}


def pca_fit(Z, var_target):
    lam, V = np.linalg.eigh(np.cov(Z, rowvar=False))
    lam, V = lam[::-1], V[:, ::-1]
    k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), var_target) + 1)
    return V[:, :k], lam[:k], k, float(np.cumsum(lam)[k - 1] / lam.sum())


def pca_stats(Z, P, lam):
    T = Z @ P
    spe = ((Z - T @ P.T) ** 2).sum(1)
    t2 = (T ** 2 / lam).sum(1)
    return spe, t2


def pca(d, q, var_target):
    names = d["feature_names"]
    mu, sd = fit_scaler(d["X_train"], names)
    Z = {s: (model_space(d[f"X_{s}"], names) - mu) / sd for s in ("train", "val", "test")}
    P, lam, k, var = pca_fit(Z["train"], var_target)
    st = {s: pca_stats(Z[s], P, lam) for s in ("val", "test")}
    info = {"n_components": k, "var_explained": var, "var_target": var_target}
    out = {}
    for i, nm in enumerate(("spe", "t2")):
        tau = float(np.quantile(st["val"][i], q))
        out[f"pca_{nm}"] = (st["test"][i], st["test"][i] > tau, {**info, "tau": tau})
    # combinado: cada estatística no quantil (1+q)/2; escore = maior razão estatística/limiar
    qc = (1 + q) / 2
    taus = [float(np.quantile(st["val"][i], qc)) for i in (0, 1)]
    r = np.maximum(st["test"][0] / taus[0], st["test"][1] / taus[1])
    out["pca_spe_or_t2"] = (r, r > 1, {**info, "q_each": qc, "tau_spe": taus[0], "tau_t2": taus[1]})
    return out


# ---------------------------------------------------------------- principal
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/deadcells")
    ap.add_argument("--q", type=float, default=0.99)
    ap.add_argument("--k", type=float, default=0.125)
    ap.add_argument("--cap", type=float, default=1.2)
    ap.add_argument("--var", type=float, default=0.95)
    a = ap.parse_args(argv)

    d = load_split(str(ROOT / a.data))
    res = {f"single_{n}": single_feature(d, n, s, a.q) for n, s in SINGLE}
    res["cusum_e_janela"] = cusum(d, "e_wmean", a.k, a.q, a.cap)
    ev = event_split(ROOT / a.data / "events.csv")
    res["cusum_e_evento"] = cusum_events(d, ev, "e", a.k, a.q, a.cap)
    res.update(pca(d, a.q, a.var))

    ver, rows = git_version(), []
    for name, (score, alarm, info) in res.items():
        m = evaluate(score, alarm, d["y_state"], d["clean"], d["periods"], step=d["step"])
        out = ROOT / "runs" / f"bl_{name}"
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "scores_test.npy", score)
        np.save(out / "alarms_test.npy", alarm)
        with open(out / "config.yaml", "w") as fh:
            yaml.safe_dump({"method": name, "data": a.data, "q": a.q, **info, **ver}, fh)
        with open(out / "metrics.json", "w") as fh:
            json.dump(m, fh, indent=1)
        rows.append({"method": name, "fa_rate": m["fa_rate"], "det_rate": m["det_rate"], "mcc": m["mcc"],
                     "auc_roc": m["auc_roc"], "detected": m["detected"],
                     **{f"lat_ev_p{i}": v for i, v in enumerate(m["latency_ev"])}, **ver})
        print(f"{name:22s} FA {m['fa_rate']:.3f} | det {m['det_rate']:.3f} | períodos {m['detected']}/{m['n_periods']} "
              f"| lat(ev) {m['latency_ev']} | MCC {m['mcc']:.3f} | AUC {m['auc_roc']:.3f}")
    (ROOT / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "baselines.csv", index=False, float_format="%.6g")
    pc = res["pca_spe"][2]
    print(f"\nPCA: {pc['n_components']} componentes, {pc['var_explained']:.1%} da variância do treino")
    print("tabela em results/baselines.csv")


if __name__ == "__main__":
    main()
