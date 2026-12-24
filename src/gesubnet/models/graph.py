"""Graph encoder and link prediction head."""

import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs):
    return nn.Sequential(nn.Linear(inputs, 32), nn.ReLU(), nn.Linear(32, 1))


class GraphEncoder(nn.Module):
    def __init__(self, patients, dim=32):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(patients, 64), nn.Linear(64, 64), nn.Linear(64, dim)]
        )
        self.edge = mlp(1)
        self.node = mlp(patients + 1)
        self.struct_proj = nn.Linear(patients, 64, bias=False)

    def forward(self, x, a):
        adj = a + torch.eye(len(a), device=a.device)
        scale = adj.sum(0).rsqrt()
        norm = scale[:, None] * adj * scale
        h = self.layers[0](norm @ x)
        # Learn a weighted common-neighbor matrix.
        edge_weight = F.softplus(self.edge(a.new_ones(1, 1)))
        mass = a.sum(0)[:, None] * edge_weight
        weights = F.softplus(self.node(torch.cat([torch.log1p(mass), x], dim=1))).T
        overlap = (a * weights) @ a.T
        overlap = overlap / (1 + overlap.sum(1, keepdim=True))
        h = h + self.struct_proj(x + overlap @ x)
        h = F.relu(h)
        h = h + F.relu(self.layers[1](norm @ h))
        out = self.layers[2](h + norm @ h)
        return F.normalize(out, dim=1, eps=1e-8)


class GraphM(nn.Module):
    """The link predictor uses graph embeddings alone (Eq. 2)."""

    def __init__(self, patients, dim=32):
        super().__init__()
        self.encoder = GraphEncoder(patients, dim)
        self.decoder = mlp(1)

    def forward(self, x, a):
        return self.encoder(x, a)

    def decode(self, h, pairs):
        i, j = pairs
        products = h[i] * h[j]
        # Unit-length graph embeddings make this a scaled cosine.
        similarity = products.sum(-1, keepdim=True) * h.size(-1) ** 0.5
        return self.decoder(similarity).flatten()
