"""Vector-quantized patient representations."""

import torch
from torch import nn
from torch.nn import functional as F


class PatientM(nn.Module):
    def __init__(self, features, dim=32, codes=32, width=8, hidden=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(features, dim), nn.BatchNorm1d(dim), nn.ReLU()
        )
        self.expand = nn.Sequential(
            nn.Linear(1, width), nn.ReLU(), nn.Linear(width, width)
        )
        self.book = nn.Embedding(codes, width)
        # Place initial centroids along the scalar projection manifold.
        with torch.no_grad():
            grid = torch.linspace(0, 3, codes).reshape(-1, 1)
            self.book.weight.copy_(self.expand(grid))
        self.reduce = nn.Linear(width, 1)
        self.decoder = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, features)
        )

    def encode(self, x):
        h = self.expand(self.encoder(x).unsqueeze(-1))
        e = self.book.weight
        distances = e.square().sum(1) - 2 * (h @ e.T)
        ids = distances.argmin(-1)
        q = self.book(ids)
        vq = F.mse_loss(q, h.detach()) + F.mse_loss(h, q.detach())
        # Straight-through estimator. One scalar per quantized coordinate.
        straight = q.detach() + (h - h.detach())
        return self.reduce(straight).squeeze(-1), vq, ids

    def forward(self, x):
        z, vq, ids = self.encode(x)
        return self.decoder(z), vq, ids
