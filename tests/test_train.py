"""Robbins–Monro converge para o quantil q. Rodar: py tests/test_train.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import rm_calibrate  # noqa: E402


def test_rm_converges_to_quantile():
    gen = torch.Generator().manual_seed(0)
    s = torch.randn(5000, generator=gen).abs()          # escores > 0, cauda como |r|
    tau = 0.0
    for _ in range(30):                                  # ~30 épocas de calibração
        tau, _ = rm_calibrate(tau, s, q=0.99, eta=0.01, batch=1, gen=gen)
    assert abs((s > tau).float().mean().item() - 0.01) < 0.004, tau
    assert abs(tau - np.quantile(s.numpy(), 0.99)) < 0.1


if __name__ == "__main__":
    test_rm_converges_to_quantile(); print("ok test_rm_converges_to_quantile")
