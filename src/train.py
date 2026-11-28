"""Treina o autoencoder MLP com a função objetivo e calibra o limiar por Robbins–Monro.

    py -m src.train --preset full --seed 0        # -> runs/ae_full_s0/

Presets (ablações do plano): mse (sem variância aprendida), rec, rec_disp, full.
Cada run salva em runs/<nome>/: config.yaml, scores_val.npy, scores_test.npy,
alarms_test.npy (limiar de Robbins–Monro), alarms_test_qoffline.npy (quantil q dos escores de
validação: ablação do Robbins–Monro, mesmo modelo), tau_trace.npy, history.npz (por época:
perdas na validação, s_j, s_k, tau e taxa de excedência — monitoramento sem rótulos, Seção 2.3),
model.pt e metrics.json (evaluate para os dois limiares). Tudo também vai para o MLflow (mlruns/).

Só dados normais entram em treino, normalização e limiar (treino e validação). O teste só é medido.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml

from src.evaluate import evaluate, load_split
from src.losses import ObjectiveLoss, fit_scaler, model_space
from src.model import MLPAE

ROOT = Path(__file__).resolve().parents[1]

DEFAULTS = dict(
    data="data/deadcells", hidden=[32], latent=8, epochs=300, batch=128, lr=1e-3, lr_s=1e-2,
    beta=0.5, gamma=1.0, learn_var=True,
    q=0.99, eta_tau=0.01, calib_frac=0.10, tau0=0.0, rm_batch=1, seed=0, device="cpu",
)
PRESETS = {
    "mse": dict(learn_var=False, beta=0.0, gamma=0.0),
    "rec": dict(beta=0.0, gamma=0.0),
    "rec_disp": dict(gamma=0.0),
    "full": {},
}


def rm_calibrate(tau: float, scores: torch.Tensor, q: float, eta: float, batch: int, gen) -> tuple[float, list]:
    """Eq. 17 numa passada pelos escores da validação normal, em ordem aleatória."""
    trace = []
    for b in torch.randperm(len(scores), generator=gen).split(batch):
        tau += eta * ((scores[b] > tau).float().mean().item() - (1 - q))
        trace.append(tau)
    return tau, trace


def _flat(m: dict, prefix: str) -> dict:
    out = {f"{prefix}{k}": v for k, v in m.items() if isinstance(v, (int, float)) and np.isfinite(v)}
    out.update({f"{prefix}lat_ev_p{i}": v for i, v in enumerate(m["latency_ev"]) if v is not None})
    return out


def git_version() -> dict:
    """Commit do código e se havia mudança não commitada em src/ (o resultado fica ligado à versão)."""
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "src"))}


def run(cfg: dict, name: str) -> dict:
    cfg = {**cfg, **git_version()}
    torch.manual_seed(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    dev = torch.device(cfg["device"])
    d = load_split(str(ROOT / cfg["data"]))
    names = d["feature_names"]
    mu, sd = fit_scaler(d["X_train"], names)
    Z = {k: torch.as_tensor((model_space(d[f"X_{k}"], names) - mu) / sd, dtype=torch.float32, device=dev)
         for k in ("train", "val", "test")}

    model = MLPAE(len(names), cfg["hidden"], cfg["latent"]).to(dev)
    loss = ObjectiveLoss(names, mu, sd, beta=cfg["beta"], gamma=cfg["gamma"]).to(dev)
    loss.s.requires_grad_(cfg["learn_var"])   # mse: s_j = 0 fixo, L_rec vira MSE/2
    opt = torch.optim.Adam([
        {"params": model.parameters(), "lr": cfg["lr"]},
        {"params": [p for p in (loss.s, loss.s_k) if p.requires_grad], "lr": cfg["lr_s"]},
    ])

    out_dir = ROOT / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as fh:
        yaml.safe_dump({**cfg, "name": name}, fh)

    # MLflow local sem servidor: SQLite em mlruns/ (o backend de arquivos foi bloqueado no MLflow 3.x)
    (ROOT / "mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlruns" / "mlflow.db").as_posix())
    if mlflow.get_experiment_by_name("ae") is None:
        mlflow.create_experiment("ae", artifact_location=(ROOT / "mlruns" / "artifacts").as_uri())
    mlflow.set_experiment("ae")
    n_ep = cfg["epochs"]
    n_cal = max(1, round(n_ep * cfg["calib_frac"]))
    tau, trace, hist = cfg["tau0"], [], {}
    with mlflow.start_run(run_name=name):
        mlflow.log_params({k: str(v) for k, v in cfg.items()})
        for ep in range(n_ep):
            model.train()
            tot = 0.0
            for b in torch.randperm(len(Z["train"]), generator=gen).split(cfg["batch"]):
                z = Z["train"][b]
                o = loss(z, model(z))
                opt.zero_grad()
                o["total"].backward()
                opt.step()
                loss.project_()
                tot += o["total"].item() * len(b)
            model.eval()
            with torch.no_grad():
                zv = Z["val"]; zhv = model(zv)
                ov, sv = loss(zv, zhv), loss.score(zv, zhv)
            if ep >= n_ep - n_cal:   # calibração nas últimas épocas, sobre a validação normal
                tau, tr = rm_calibrate(tau, sv.cpu(), cfg["q"], cfg["eta_tau"], cfg["rm_batch"], gen)
                trace += tr
            # monitoramento sem rótulos (Seção 2.3): perdas na validação, s_j e taxa de excedência
            ep_log = {"train_total": tot / len(Z["train"]), "tau": tau,
                      "val_exceed": (sv > tau).float().mean().item(),
                      **{f"val_{k}": v.item() for k, v in ov.items()}}
            for k, v in ep_log.items():
                hist.setdefault(k, []).append(v)
            hist.setdefault("s", []).append(loss.s.detach().cpu().numpy().copy())
            hist.setdefault("s_k", []).append(loss.s_k.detach().cpu().numpy().copy())
            mlflow.log_metrics({**ep_log, **{f"s_{n}": float(v) for n, v in zip(names, hist["s"][-1])},
                                **{f"s_k{i + 1}": float(v) for i, v in enumerate(hist["s_k"][-1])}}, step=ep)

        with torch.no_grad():
            s_val = loss.score(Z["val"], model(Z["val"])).cpu().numpy()
            s_test = loss.score(Z["test"], model(Z["test"])).cpu().numpy()
        tau_q = float(np.quantile(s_val, cfg["q"]))
        alarms = {"rm": s_test > tau, "qoffline": s_test > tau_q}
        metrics = {k: evaluate(s_test, a, d["y_state"], d["clean"], d["periods"], step=d["step"])
                   for k, a in alarms.items()}
        metrics["rm"].update(tau=tau, fa_val=float((s_val > tau).mean()))
        metrics["qoffline"].update(tau=tau_q)

        np.save(out_dir / "scores_val.npy", s_val)
        np.save(out_dir / "scores_test.npy", s_test)
        np.save(out_dir / "alarms_test.npy", alarms["rm"])
        np.save(out_dir / "alarms_test_qoffline.npy", alarms["qoffline"])
        np.save(out_dir / "tau_trace.npy", np.array(trace))
        np.savez(out_dir / "history.npz", **{k: np.array(v) for k, v in hist.items()})
        torch.save({"model": model.state_dict(), "loss": loss.state_dict()}, out_dir / "model.pt")
        with open(out_dir / "metrics.json", "w") as fh:
            json.dump(metrics, fh, indent=1)
        mlflow.log_metrics({**_flat(metrics["rm"], "test_rm_"), **_flat(metrics["qoffline"], "test_q_")})
        mlflow.log_artifacts(str(out_dir))
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=PRESETS, default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device")
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    cfg = {**DEFAULTS, **PRESETS[a.preset], "seed": a.seed, "preset": a.preset}
    cfg.update({k: v for k, v in (("epochs", a.epochs), ("device", a.device)) if v is not None})
    m = run(cfg, a.name or f"ae_{a.preset}_s{a.seed}")
    for k, v in m.items():
        print(f"{k:9s} FA {v['fa_rate']:.3f} | det {v['det_rate']:.3f} | períodos {v['detected']}/{v['n_periods']} "
              f"| lat(ev) {v['latency_ev']} | MCC {v['mcc']:.3f} | AUC {v['auc_roc']:.3f} | tau {v['tau']:.3f}")


if __name__ == "__main__":
    main()
