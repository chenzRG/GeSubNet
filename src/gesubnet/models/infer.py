"""Subtype-specific expression reconstruction."""

from copy import deepcopy

from torch import nn


class InferM(nn.Module):
    """Optimize only a subtype copy of theta by expression reconstruction (Eq. 3)."""

    def __init__(self, graph):
        super().__init__()
        self.encoder = deepcopy(graph.encoder).requires_grad_(True)

    def forward(self, context, adjacency, patient_codes, observed):
        gene_codes = self.encoder(context, adjacency)
        return patient_codes.detach() @ gene_codes[observed].T
