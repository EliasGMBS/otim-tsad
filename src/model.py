"""Autoencoder MLP sobre o vetor de features de cada janela (espaço do modelo, padronizado)."""
from torch import nn


class MLPAE(nn.Module):
    def __init__(self, n_in: int, hidden=(32,), latent: int = 8):
        super().__init__()
        enc, dec = [], []
        dims = [n_in, *hidden, latent]
        for a, b in zip(dims[:-1], dims[1:]):
            enc += [nn.Linear(a, b), nn.ReLU()]
        dims = dims[::-1]
        for a, b in zip(dims[:-1], dims[1:]):
            dec += [nn.Linear(a, b), nn.ReLU()]
        self.encoder = nn.Sequential(*enc[:-1])   # latente e saída lineares
        self.decoder = nn.Sequential(*dec[:-1])

    def forward(self, z):
        return self.decoder(self.encoder(z))
