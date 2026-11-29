"""Função objetivo da proposta (Edmar), com as adaptações aceitas em 26/11.

    L_total = L_rec + beta * L_disp + gamma * L_calo

Convenções
- Espaço do modelo (model_space): log nas 9 features _wstd, depois z-score com média mu e desvio d
  do treino nesse espaço (não é o scaler.json, que é da escala física). O desvio é d_j;
  s_j = log sigma_j^2 é só o parâmetro treinável.
- z, zh: entrada e reconstrução padronizadas, shape (B, F), na ordem de feature_names do windows.npz.
- Escala física (phys): y = mu + d * z, com exp(y) nas _wstd, então o desvio reconstruído é sempre > 0.
- s_j (F valores) e s_k (6 valores) são treináveis. O clamp em [-6, 6] é uma projeção feita depois
  do passo do otimizador (project_), não dentro da perda.
- Janelas com poucos eventos com cluster já saem em build_windows.py (MIN_EV = 50).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

VARS = ["e", "et", "eta", "phi", "reta", "rphi", "rhad", "eratio", "weta2"]


def log_mask(feature_names) -> np.ndarray:
    return np.array([str(f).endswith("_wstd") for f in feature_names])


def model_space(X, feature_names) -> np.ndarray:
    """Escala física -> espaço do modelo: log nas _wstd (cauda pesada; todas > 0 no treino)."""
    X = np.array(X, dtype="float64")
    m = log_mask(feature_names)
    X[:, m] = np.log(X[:, m])
    return X


def fit_scaler(X_train, feature_names) -> tuple[np.ndarray, np.ndarray]:
    """mu e d no espaço do modelo, só com o treino."""
    Xm = model_space(X_train, feature_names)
    return Xm.mean(0), Xm.std(0)


class ObjectiveLoss(nn.Module):
    def __init__(self, feature_names, mu, d, beta=0.5, gamma=1.0,
                 eps_c=1e-4, eps_s=1e-6, eps_disp_scale=1.0, s_clamp=6.0):
        super().__init__()
        ix = {str(n): i for i, n in enumerate(feature_names)}
        self.register_buffer("mu", torch.as_tensor(np.asarray(mu), dtype=torch.float32))
        self.register_buffer("d", torch.as_tensor(np.asarray(d), dtype=torch.float32))
        self.register_buffer("logm", torch.as_tensor(log_mask(feature_names)))
        self.mean_idx = [ix[f"{v}_wmean"] for v in VARS]
        self.std_idx = [ix[f"{v}_wstd"] for v in VARS]
        # eps_i do L_disp: proporcional à dispersão típica da variável (média geométrica de v_wstd
        # no treino = exp(mu) no espaço log). Um eps pequeno faria o denominador de eta e phi
        # (média ~ 0) cruzar o zero.
        self.register_buffer("eps_disp", eps_disp_scale * torch.exp(self.mu[self.std_idx]))
        self.c = {k: ix[k] for k in ("reta_wmean", "rphi_wmean", "reta_wstd",
                                     "rhad_wstd", "rhad_wmean", "et_wmean")}
        self.beta, self.gamma = beta, gamma
        self.eps_c, self.eps_s, self.s_clamp = eps_c, eps_s, s_clamp
        self.s = nn.Parameter(torch.zeros(len(ix)))   # s_j = log sigma_j^2
        self.s_k = nn.Parameter(torch.zeros(6))       # log sigma_k^2 do L_calo

    def phys(self, z):
        y = self.mu + self.d * z
        # where duplo: exp só nas colunas log, para e_wmean ~ 6e4 não virar inf e dar gradiente NaN
        return torch.where(self.logm, torch.exp(torch.where(self.logm, y, torch.zeros_like(y))), y)

    def rec(self, z, zh):
        r = z - zh
        return (0.5 * torch.exp(-self.s) * r ** 2 + 0.5 * self.s).mean()

    def disp(self, x, xh):
        ratio = lambda t: t[:, self.std_idx] / (t[:, self.mean_idx] + self.eps_disp)
        return ((ratio(xh) - ratio(x)) ** 2).mean()

    def q(self, x):
        c, ec, es = self.c, self.eps_c, self.eps_s
        R_eta, R_phi, R_had = x[:, c["reta_wmean"]], x[:, c["rphi_wmean"]], x[:, c["rhad_wmean"]]
        S_eta, S_had, E_T = x[:, c["reta_wstd"]], x[:, c["rhad_wstd"]], x[:, c["et_wmean"]]
        # R > 1 na reconstrução é cortado para o log não virar NaN (desvios já são > 0 via exp)
        log_ = lambda t, e: torch.log(torch.clamp(t + e, min=e))
        return torch.stack([
            log_(1 - R_eta, ec),                                   # q1 vazamento do núcleo em eta
            log_(1 - R_phi, ec),                                   # q2 o mesmo em phi
            log_(S_eta, es),                                       # q3 dispersão do núcleo
            log_(S_had, es),                                       # q4 termômetro de ruído hadrônico
            torch.asinh(R_had / (torch.clamp(S_had, min=0) + es)),  # q5 vazamento em unidades de ruído
            log_(S_had * E_T, es),                                 # q6 ruído em unidades de energia
        ], dim=1)

    def calo(self, x, xh):
        dq = self.q(x) - self.q(xh)
        return (0.5 * torch.exp(-self.s_k) * dq ** 2 + 0.5 * self.s_k).mean()

    def forward(self, z, zh) -> dict:
        out = {"rec": self.rec(z, zh)}
        total = out["rec"]
        if self.beta or self.gamma:
            x, xh = self.phys(z), self.phys(zh)
            if self.beta:
                out["disp"] = self.disp(x, xh)
                total = total + self.beta * out["disp"]
            if self.gamma:
                out["calo"] = self.calo(x, xh)
                total = total + self.gamma * out["calo"]
        out["total"] = total
        return out

    def score(self, z, zh):
        """Eq. 16: s(x) = max_c |r_c| / sigma_c."""
        return ((z - zh).abs() * torch.exp(-0.5 * self.s)).max(dim=1).values

    @torch.no_grad()
    def project_(self):
        self.s.clamp_(-self.s_clamp, self.s_clamp)
        self.s_k.clamp_(-self.s_clamp, self.s_clamp)
