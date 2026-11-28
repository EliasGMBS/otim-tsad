"""Testes das perdas. Rodar: py -m pytest tests  (ou  py tests/test_losses.py)"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.losses import ObjectiveLoss, fit_scaler, model_space  # noqa: E402

DATA = ROOT / "data" / "deadcells"


def _setup(**kw):
    z = np.load(DATA / "windows.npz")
    names = [str(n) for n in z["feature_names"]]
    mu, d = fit_scaler(z["X_train"], names)
    loss = ObjectiveLoss(names, mu, d, **kw)
    Z = torch.as_tensor((model_space(z["X_train"], names) - mu) / d, dtype=torch.float32)
    return loss, Z


def test_phys_roundtrip():
    z = np.load(DATA / "windows.npz")
    loss, Z = _setup()
    assert np.allclose(loss.phys(Z).double().numpy(), z["X_train"], rtol=1e-4)


def test_zero_residual():
    loss, Z = _setup()
    out = loss(Z, Z.clone())
    for k in ("rec", "disp", "calo", "total"):
        assert abs(out[k].item()) < 1e-6, (k, out[k].item())


def test_sigma_converges_to_mse():
    """Eq. 4: com o resíduo fixo, o mínimo em s_j é sigma_j^2 = MSE_j (idem s_k com dq_k)."""
    torch.manual_seed(0)
    loss, Z = _setup()
    Zh = Z + torch.randn_like(Z) * torch.linspace(0.1, 1.0, Z.shape[1])
    opt = torch.optim.Adam([loss.s, loss.s_k], lr=0.05)
    for _ in range(1500):
        opt.zero_grad()
        loss(Z, Zh)["total"].backward()
        opt.step()
        loss.project_()
    mse = ((Z - Zh) ** 2).mean(0)
    dq2 = ((loss.q(loss.phys(Z)) - loss.q(loss.phys(Zh))) ** 2).mean(0)
    assert torch.allclose(loss.s.exp(), mse, rtol=0.02), (loss.s.exp(), mse)
    expect_k = dq2.clamp(np.exp(-6), np.exp(6))   # o clamp limita o ótimo atingível
    assert torch.allclose(loss.s_k.exp(), expect_k, rtol=0.02), (loss.s_k.exp(), expect_k)


def test_finite_grads_and_score():
    torch.manual_seed(1)
    loss, Z = _setup()
    Zh = (Z + 3 * torch.randn_like(Z)).requires_grad_()   # ruído grande: reconstrução fora do domínio
    out = loss(Z, Zh)
    out["total"].backward()
    assert all(torch.isfinite(v) for v in out.values())
    assert torch.isfinite(Zh.grad).all()
    s = loss.score(Z, Zh)
    assert s.shape == (len(Z),) and torch.allclose(s, (Z - Zh).abs().max(1).values)


def test_project_clamps():
    loss, _ = _setup()
    with torch.no_grad():
        loss.s.fill_(10.0); loss.s_k.fill_(-10.0)
    loss.project_()
    assert loss.s.max() == 6 and loss.s_k.min() == -6


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
