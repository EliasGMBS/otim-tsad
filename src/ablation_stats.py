"""Análise estatística das ablações do autoencoder, pareada por seed (definida no DECISOES.md, 29/11).

    python -m src.ablation_stats      # lê results/ablation_seeds.csv e results/baselines.csv
                                      # grava results/ablation_stats.csv

Família principal (AUC-ROC, Holm sobre as 3): rec − mse, rec_disp − rec, full − rec_disp.
Para cada comparação: diferença média, IC 95% por bootstrap pareado, nº de seeds com diferença > 0
e Wilcoxon pareado bicaudal. MCC, falso alarme e detecção vão como exploratórios (sem correção).
Também: em quantas seeds cada preset fica abaixo de cada baseline de referência.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
PRESETS = ["mse", "rec", "rec_disp", "full"]
COMPARISONS = [("rec", "mse", "variância aprendida"), ("rec_disp", "rec", "ℒ_disp"),
               ("full", "rec_disp", "ℒ_calo")]
METRICS = [("auc_roc", True), ("mcc", False), ("fa_rate", False), ("det_rate", False)]
REFERENCES = ["single_frac_no_cluster", "pca_t2", "cusum_e_evento"]
N_BOOT, SEED = 10_000, 0


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(x, rng):
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(1)
    return np.quantile(means, [0.025, 0.975])


def main():
    df = pd.read_csv(ROOT / "results" / "ablation_seeds.csv")
    df = df[df.threshold == "rm"]
    rng = np.random.default_rng(SEED)
    rows = []
    for metric, primary in METRICS:
        tab = df.pivot(index="seed", columns="preset", values=metric)
        for a, b, label in COMPARISONS:
            x = (tab[a] - tab[b]).to_numpy()
            lo, hi = boot_ci(x, rng)
            p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
            rows.append({"metric": metric, "family": "principal" if primary else "exploratória",
                         "comparison": f"{a} - {b}", "effect": label, "n_seeds": len(x),
                         "mean_diff": x.mean(), "ci95_low": lo, "ci95_high": hi,
                         "n_positive": int((x > 0).sum()), "p_wilcoxon": p})
    out = pd.DataFrame(rows)
    prim = out.family == "principal"
    out["p_holm"] = np.nan
    out.loc[prim, "p_holm"] = holm(out.loc[prim, "p_wilcoxon"])

    # AE x baselines de referência (escore e limiar determinísticos: comparação por seed)
    bl = pd.read_csv(ROOT / "results" / "baselines.csv").set_index("method")
    ref_rows = []
    for preset in PRESETS:
        sub = df[df.preset == preset]
        for ref in REFERENCES:
            for metric in ("auc_roc", "mcc"):
                ref_rows.append({"preset": preset, "reference": ref, "metric": metric,
                                 "ae_mean": sub[metric].mean(), "ae_std": sub[metric].std(),
                                 "reference_value": bl.loc[ref, metric],
                                 "seeds_below": int((sub[metric] < bl.loc[ref, metric]).sum()),
                                 "n_seeds": len(sub)})
    refs = pd.DataFrame(ref_rows)

    out.to_csv(ROOT / "results" / "ablation_stats.csv", index=False, float_format="%.6g")
    refs.to_csv(ROOT / "results" / "ae_vs_baselines.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 200)
    print("Comparações pareadas por seed (limiar Robbins–Monro):\n")
    show = out.copy()
    show["IC 95%"] = show.apply(lambda r: f"[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]", axis=1)
    print(show[["metric", "family", "comparison", "mean_diff", "IC 95%", "n_positive", "p_wilcoxon", "p_holm"]]
          .round(4).to_string(index=False))
    print("\nAE x referências (seeds abaixo da referência, de 10):\n")
    print(refs.pivot_table(index=["preset"], columns=["reference", "metric"], values="seeds_below")
          .reindex(PRESETS).to_string())
    print("\ngravado em results/ablation_stats.csv e results/ae_vs_baselines.csv")


if __name__ == "__main__":
    main()
