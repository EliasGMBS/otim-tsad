"""Tabela das ablações do AE: média ± desvio sobre as seeds, para os dois limiares, e qual feature
dá o escore máximo (Eq. 16) nas janelas de teste com alarme.

    py -m src.summarize        # lê runs/ae_<preset>_s<seed>/ e grava runs/summary.json e, em results/:
        ablation_seeds.csv         uma linha por preset × seed × limiar
        argmax_features.csv        feature do escore máximo nas janelas de teste com alarme (RM), por preset
        monitoring_epochs.csv      trajetórias por época (tau, excedência, perdas na validação, s_j, s_k)
        monitoring_tau_trace.csv   passos do Robbins–Monro (1 a cada 10), das runs em MONITOR_RUNS
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
import yaml

from src.evaluate import load_split
from src.losses import ObjectiveLoss, fit_scaler, model_space
from src.model import MLPAE
from src.train import PRESETS, ROOT

KEYS = ("fa_rate", "det_rate", "mcc", "auc_roc")
MONITOR_RUNS = [("full", 0), ("full", 1)]   # as duas primeiras seeds pelo número, não pelo resultado


def argmax_features(run_dir, d, names, Zte) -> Counter:
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    mu, sd = fit_scaler(d["X_train"], names)
    model, loss = MLPAE(len(names), cfg["hidden"], cfg["latent"]), ObjectiveLoss(names, mu, sd)
    st = torch.load(run_dir / "model.pt")
    model.load_state_dict(st["model"]); loss.load_state_dict(st["loss"])
    with torch.no_grad():
        j = ((Zte - model(Zte)).abs() * torch.exp(-0.5 * loss.s)).argmax(1).numpy()
    a = np.load(run_dir / "alarms_test.npy")
    return Counter(str(names[i]) for i in j[a])


def main():
    d = load_split(str(ROOT / "data" / "deadcells"))
    names = d["feature_names"]
    mu, sd = fit_scaler(d["X_train"], names)
    Zte = torch.as_tensor((model_space(d["X_test"], names) - mu) / sd, dtype=torch.float32)
    summary, counts = {}, {}
    for p in PRESETS:
        runs = sorted((ROOT / "runs").glob(f"ae_{p}_s*"))
        if not runs:
            continue
        ms = [json.load(open(r / "metrics.json")) for r in runs]
        row = {"seeds": len(runs)}
        for thr in ("rm", "qoffline"):
            for k in KEYS:
                v = np.array([m[thr][k] for m in ms])
                row[f"{thr}_{k}"] = (float(v.mean()), float(v.std(ddof=1)))   # desvio amostral entre seeds
            lat = np.array([[np.nan if x is None else x for x in m[thr]["latency_ev"]] for m in ms], float)
            row[f"{thr}_latency_ev"] = np.nanmean(lat, 0).round(0).tolist()
            row[f"{thr}_detected"] = [m[thr]["detected"] for m in ms]
        cnt = counts[p] = sum((argmax_features(r, d, names, Zte) for r in runs), Counter())
        tot = sum(cnt.values())
        row["argmax_alarms"] = {k: round(v / tot, 3) for k, v in cnt.most_common(4)}
        summary[p] = row

    print("| preset | limiar | FA | detecção | MCC | AUC | latência média (ev) | períodos |")
    print("|---|---|---|---|---|---|---|---|")
    f = lambda t, pct: f"{100*t[0]:.1f} ± {100*t[1]:.1f}%" if pct else f"{t[0]:.3f} ± {t[1]:.3f}"
    for p, r in summary.items():
        for thr in ("rm", "qoffline"):
            print(f"| {p} | {thr} | {f(r[thr+'_fa_rate'], 1)} | {f(r[thr+'_det_rate'], 1)} | "
                  f"{f(r[thr+'_mcc'], 0)} | {f(r[thr+'_auc_roc'], 0)} | {r[thr+'_latency_ev']} | {r[thr+'_detected']} |")
    print("\nfeature do escore máximo nas janelas com alarme (RM, todas as seeds):")
    for p, r in summary.items():
        print(f"  {p:9s} {r['argmax_alarms']}")
    with open(ROOT / "runs" / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    seeds_table()
    rows = [{"preset": p, "feature": f, "n_alarms": n, "frac": n / sum(c.values())}
            for p, c in counts.items() for f, n in c.most_common()]
    pd.DataFrame(rows).to_csv(ROOT / "results" / "argmax_features.csv", index=False, float_format="%.4g")
    monitoring_tables(names)


def monitoring_tables(names):
    """Trajetórias de monitoramento de poucas runs, versionadas para a figura não depender de runs/."""
    ep, tr = [], []
    for p, s in MONITOR_RUNS:
        r = ROOT / "runs" / f"ae_{p}_s{s}"
        h = np.load(r / "history.npz")
        n_ep = len(h["tau"])
        ep.append(pd.DataFrame({
            "preset": p, "seed": s, "epoch": np.arange(n_ep),
            **{k: h[k] for k in h.files if k not in ("s", "s_k")},
            **{f"s_{n}": h["s"][:, j] for j, n in enumerate(names)},
            **{f"s_k{i + 1}": h["s_k"][:, i] for i in range(h["s_k"].shape[1])},
        }))
        t = np.load(r / "tau_trace.npy")
        n_val = len(np.load(r / "scores_val.npy"))   # um passo por janela de validação (|B| = 1)
        start = n_ep - len(t) // n_val               # primeira época de calibração
        i = np.unique(np.r_[np.arange(0, len(t), 10), len(t) - 1])
        tr.append(pd.DataFrame({
            "preset": p, "seed": s, "step": i + 1, "epoch": start + (i + 1) / n_val, "tau": t[i],
            "tau_qoffline": json.load(open(r / "metrics.json"))["qoffline"]["tau"], "n_val": n_val,
        }))
    pd.concat(ep).to_csv(ROOT / "results" / "monitoring_epochs.csv", index=False, float_format="%.6g")
    pd.concat(tr).to_csv(ROOT / "results" / "monitoring_tau_trace.csv", index=False, float_format="%.6g")


def seeds_table():
    """Tabela por seed, versionada em results/, para a comparação pareada entre presets."""
    rows = []
    for r in sorted((ROOT / "runs").glob("ae_*_s*")):
        cfg = yaml.safe_load(open(r / "config.yaml"))
        h = np.load(r / "history.npz")
        for thr, m in json.load(open(r / "metrics.json")).items():
            rows.append({
                "preset": cfg["preset"], "seed": cfg["seed"], "threshold": thr, "tau": m["tau"],
                **{k: m[k] for k in (*KEYS, "detected")},
                **{f"lat_ev_p{i}": v for i, v in enumerate(m["latency_ev"])},
                "fa_val": float((np.load(r / "scores_val.npy") > m["tau"]).mean()),
                "val_total_final": float(h["val_total"][-1]),
                "git_commit": cfg["git_commit"], "git_dirty": cfg["git_dirty"],
            })
    out = ROOT / "results" / "ablation_seeds.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).sort_values(["preset", "seed", "threshold"]).to_csv(out, index=False, float_format="%.6g")
    print(f"\n{len(rows)} linhas em {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
