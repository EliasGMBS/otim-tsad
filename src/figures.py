"""Figuras do artigo (dados, baselines e ablações). Não precisa das runs locais: usa só o que está no git.

    python -m src.figures      # -> paper/figs/*.pdf e *.png

fig_series     linha do tempo do teste: fração sem cluster, e_wmean e T² da PCA, com os períodos de
               defeito sombreados e o limiar tirado da validação
fig_ablation   AUC-ROC por seed nos 4 presets (linhas pareadas), média e baselines de referência
fig_monitoring monitoramento sem rótulos (Seção 2.3) do AE completo: σⱼ² por época, τ do Robbins–Monro
               e taxa de excedência na validação. Lê results/monitoring_*.csv (gerados por
               src.summarize a partir do history.npz e do tau_trace.npy das runs)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baselines import pca_fit, pca_stats
from src.evaluate import load_split
from src.losses import fit_scaler, model_space

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figs"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#efefef"
PRESET_LABEL = {"mse": "MSE", "rec": r"$\mathcal{L}_{rec}$", "rec_disp": r"+ $\mathcal{L}_{disp}$",
                "full": r"+ $\mathcal{L}_{calo}$"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
COL_W = 3.5   # largura de uma coluna IEEE (polegadas)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"paper/figs/{name}.pdf")


def shade_periods(ax, d, ev):
    for p in d["periods"]:
        ax.axvspan(p["eventNumber_start"], p["eventNumber_end"], color=SHADE, lw=0, zorder=0)
    ax.set_xlim(ev.min(), ev.max())


def fig_series(d):
    names = d["feature_names"]
    ev = d["eventNumber_last_test"]
    j_occ, j_e = names.index("frac_no_cluster"), names.index("e_wmean")
    mu, sd = fit_scaler(d["X_train"], names)
    Z = {s: (model_space(d[f"X_{s}"], names) - mu) / sd for s in ("train", "val", "test")}
    P, lam, k, _ = pca_fit(Z["train"], 0.95)
    t2_val, t2_test = pca_stats(Z["val"], P, lam)[1], pca_stats(Z["test"], P, lam)[1]

    panels = [
        (100 * d["X_test"][:, j_occ], 100 * np.quantile(d["X_val"][:, j_occ], 0.99), "Sem cluster (%)", False),
        (d["X_test"][:, j_e] / 1e3, np.quantile(d["X_val"][:, j_e], 0.01) / 1e3, r"$\overline{E}$ (GeV)", False),
        (t2_test, np.quantile(t2_val, 0.99), rf"$T^2$ (PCA, {k} comp.)", True),
    ]
    # quebra a linha nos buracos de eventNumber (blocos removidos), em vez de ligar por cima deles
    gap = np.r_[False, np.diff(ev) > 2 * d["step"]]
    evp = np.insert(ev.astype(float), np.flatnonzero(gap), np.nan)
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 3.6), sharex=True)
    for ax, (y, thr, label, logy) in zip(axes, panels):
        shade_periods(ax, d, ev)
        ax.plot(evp, np.insert(y.astype(float), np.flatnonzero(gap), np.nan), color=BLUE, lw=0.8, zorder=2)
        ax.axhline(thr, color=INK2, lw=0.8, ls="--", zorder=1)
        ax.set_ylabel(label)
        if logy:
            ax.set_yscale("log")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    axes[0].legend([Line2D([], [], color=BLUE, lw=0.8), Line2D([], [], color=INK2, lw=0.8, ls="--"),
                    Patch(color=SHADE)], ["janela de teste", "limiar (validação)", "período de defeito"],
                   loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
                   handlelength=1.6, columnspacing=1.0)
    axes[-1].set_xlabel("eventNumber (último evento da janela)")
    fig.align_ylabels(axes)
    save(fig, "fig_series")


def fig_ablation():
    df = pd.read_csv(ROOT / "results" / "ablation_seeds.csv")
    df = df[df.threshold == "rm"]
    bl = pd.read_csv(ROOT / "results" / "baselines.csv").set_index("method")
    presets = list(PRESET_LABEL)
    tab = df.pivot(index="seed", columns="preset", values="auc_roc")[presets]
    x = np.arange(len(presets))

    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for _, row in tab.iterrows():
        ax.plot(x, row.values, color="#b3b3b3", lw=0.6, marker="o", ms=2.5, zorder=2)
    ax.plot(x, tab.mean().values, color=BLUE, lw=2, marker="o", ms=5, zorder=3,
            markeredgecolor="white", markeredgewidth=1)
    refs = [("single_frac_no_cluster", "ocupação", ORANGE, "--"), ("pca_t2", r"PCA $T^2$", AQUA, ":")]
    for (method, label, color, ls), va in zip(refs, ("bottom", "top")):
        v = bl.loc[method, "auc_roc"]
        ax.hlines(v, -0.3, x[-1] + 0.15, color=color, lw=1.2, ls=ls, zorder=1)
        ax.text(x[-1] + 0.2, v, f"{label} ({v:.3f})", va=va, ha="left", fontsize=6.5, color=INK)
    ax.text(x[0] - 0.08, tab["mse"].mean(), "média", va="center", ha="right", fontsize=6.5, color=INK)
    ax.text(x[0] - 0.08, tab["mse"].min(), "seeds", va="center", ha="right", fontsize=6.5, color=INK2)
    ax.set_xticks(x, [PRESET_LABEL[p] for p in presets])
    ax.set_xlim(-0.6, len(presets) - 1 + 1.25)
    ax.set_ylabel("AUC-ROC (teste)")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_ablation")


def fig_monitoring(q=0.99, s_clamp=6.0):
    ep = pd.read_csv(ROOT / "results" / "monitoring_epochs.csv")
    tr = pd.read_csv(ROOT / "results" / "monitoring_tau_trace.csv")
    seeds, colors = sorted(ep.seed.unique()), (BLUE, ORANGE)
    ep["x"] = ep.epoch + 1                       # épocas concluídas, mesma escala do tau_trace
    cal0 = tr.epoch.min() - tr.step.min() / tr.n_val.iloc[0]   # início da calibração
    s_cols = [c for c in ep if c.startswith("s_") and not c[2:].startswith("k")]

    fig = plt.figure(figsize=(COL_W, 4.4))
    gs = fig.add_gridspec(3, 1, height_ratios=(1.3, 1, 1), hspace=0.75)
    ax_s = fig.add_subplot(gs[0])
    ax_t = fig.add_subplot(gs[1])
    ax_e = fig.add_subplot(gs[2], sharex=ax_t)

    # (a) σⱼ² = exp(sⱼ) da primeira seed; destaque para as features de ocupação
    e0 = ep[ep.seed == seeds[0]]
    hl = {"s_frac_no_cluster": (ORANGE, "frac_no_cluster"), "s_mean_n_clusters": (AQUA, "mean_n_clusters")}
    ax_s.axvspan(cal0, e0.x.max(), color=SHADE, lw=0, zorder=0)
    for c in s_cols:
        color, label = hl.get(c, ("#b3b3b3", None))
        ax_s.plot(e0.x, np.exp(e0[c]), color=color, lw=1.0 if label else 0.5, label=label, zorder=3 if label else 2)
    ax_s.plot([], [], color="#b3b3b3", lw=0.5, label="demais features")
    ax_s.axhline(np.exp(-s_clamp), color=INK2, lw=0.8, ls=":", zorder=1)
    ax_s.text(e0.x.max(), np.exp(-s_clamp), "limite da projeção", va="bottom", ha="right", fontsize=6.5, color=INK2)
    ax_s.set_yscale("log")
    ax_s.set_xlim(0, e0.x.max())
    ax_s.set_ylabel(r"$\sigma_j^2$")
    ax_s.set_xlabel("época")
    ax_s.legend(loc="lower center", bbox_to_anchor=(0.62, 0.2), frameon=False, handlelength=1.6)
    ax_s.set_title(f"(a) variâncias aprendidas (seed {seeds[0]}; sombreado: calibração)", loc="left")

    # (b) τ ao longo dos passos do Robbins–Monro; tracejado: quantil q offline da validação final
    for s, color in zip(seeds, colors):
        t = tr[tr.seed == s]
        ax_t.plot(t.epoch, t.tau, color=color, lw=0.8, label=f"seed {s}")
        ax_t.axhline(t.tau_qoffline.iloc[0], color=color, lw=0.8, ls="--")
    ax_t.plot([], [], color=INK2, lw=0.8, ls="--", label=f"quantil {q:g} offline")
    ax_t.set_ylabel(r"$\tau$")
    ax_t.legend(loc="lower right", frameon=False, handlelength=1.6)
    ax_t.set_title("(b) limiar de Robbins–Monro", loc="left")
    plt.setp(ax_t.get_xticklabels(), visible=False)

    # (c) excedência na validação ao fim de cada época de calibração, com faixa binomial de 95% em 1 − q
    n_val = tr.n_val.iloc[0]
    band = 1.96 * np.sqrt(q * (1 - q) / n_val)
    ax_e.axhspan(100 * max(1 - q - band, 1e-4), 100 * (1 - q + band), color=SHADE, lw=0, zorder=0)
    ax_e.axhline(100 * (1 - q), color=INK2, lw=0.8, ls="--", zorder=1)
    for s, color in zip(seeds, colors):
        e = ep[(ep.seed == s) & (ep.x > cal0)]
        ax_e.plot(e.x, 100 * e.val_exceed, color=color, lw=0.8, marker="o", ms=2, zorder=2)
    ax_e.set_yscale("log")
    ax_e.set_yticks([0.5, 1, 2, 5, 10], ["0,5", "1", "2", "5", "10"])
    ax_e.minorticks_off()
    ax_e.set_ylabel("excedência (%)")
    ax_e.set_xlabel("época")
    ax_e.set_xlim(cal0, ep.x.max())
    ax_e.set_title(rf"(c) excedência na validação ($n$ = {n_val}; faixa binomial 95%)", loc="left")
    fig.align_ylabels([ax_s, ax_t, ax_e])
    save(fig, "fig_monitoring")


def main():
    d = load_split(str(ROOT / "data" / "deadcells"))
    fig_series(d)
    fig_ablation()
    fig_monitoring()


if __name__ == "__main__":
    main()
