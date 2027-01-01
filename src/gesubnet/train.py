"""The three training stages share a single cohort and a fixed node order."""

import logging
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import torch
from torch.nn import functional as F

from .models import GraphM, InferM, PatientM
from .result import Result

log = logging.getLogger(__name__)


def _step(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def _progress(loss, epoch, epochs, stage, history, subtype=None):
    value = loss.item()
    if history is not None:
        history.append(
            {"stage": stage, "subtype": subtype, "epoch": epoch, "loss": value}
        )
    if subtype is not None:
        stage = f"{stage} [{subtype}]"
    if epoch in (1, epochs) or epoch % 20 == 0:
        log.info("%s %d/%d loss %.5f", stage, epoch, epochs, value)


def _patients(x, epochs, history=None):
    p = PatientM(x.size(1)).to(x.device)
    opt = torch.optim.Adam(p.parameters(), lr=1e-4)
    for epoch in range(1, epochs + 1):
        total = x.new_zeros(())
        batches = list(torch.randperm(len(x), device=x.device).split(32))
        # BatchNorm requires two or more samples in training mode.
        if len(batches[-1]) == 1:
            batches[-2:] = [
                batches[-2][:-1],
                torch.cat((batches[-2][-1:], batches[-1])),
            ]
        for ids in batches:
            y, vq, _ = p(x[ids])
            loss = F.mse_loss(y, x[ids]) + vq
            _step(opt, loss)
            total += loss.detach() * len(ids)
        _progress(total / len(x), epoch, epochs, "Patient-M", history)
    p.eval().requires_grad_(False)
    z = p.encode(x)[0]
    if not torch.isfinite(z).all() or not (z != z[0]).any():
        raise ValueError(
            "Patient codes collapsed. Check input scaling and sample diversity."
        )
    return p, z


def _graph(context, a, epochs, history=None):
    g = GraphM(context.size(1)).to(context.device)
    pairs = torch.triu_indices(len(a), len(a), 1, device=a.device)
    prior = a[tuple(pairs)].bool()
    pos, neg = pairs[:, prior], pairs[:, ~prior]
    # Start the link classifier at the median pair similarity.
    with torch.no_grad():
        w = torch.linspace(-1, 1, 32, device=a.device)
        g.decoder[0].weight[:, 0] = w
        g.decoder[0].bias.zero_()
        g.decoder[2].weight[0] = w / w.square().sum() * 2
        h = g(context, a)
        u, v = pairs
        center = (h[u] * h[v]).sum(1).median() * h.size(1) ** 0.5
        g.decoder[2].bias.copy_(-center)
    # Equation 2 uses all distinct, unordered pairs.
    train_pairs = torch.cat([pos, neg], 1)
    count = pos.size(1)
    target = (torch.arange(train_pairs.size(1), device=a.device) < count).float()
    opt = torch.optim.Adam(g.parameters(), lr=0.01)
    for epoch in range(1, epochs + 1):
        logits = g.decode(g(context, a), train_pairs)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        _step(opt, loss)
        _progress(loss, epoch, epochs, "Graph-M", history)
        # Check after the update so the saved weights match the stopping step.
        if epoch >= 15:
            with torch.no_grad():
                recovered = (g.decode(g(context, a), pos).sigmoid() >= 0.5).sum()
            if 2 * recovered >= count:
                log.info("Graph-M stopped at epoch %d", epoch)
                break
    return g.eval().requires_grad_(False)


def _infer(graph, context, a, observed, mask, z, epochs, label, history=None):
    # Keep the cohort context fixed and select subtype samples in the loss.
    target = context[observed][:, mask].T
    codes = z[mask].detach()
    model = InferM(graph).train()
    opt = torch.optim.Adam(model.encoder.parameters(), lr=0.003)
    for epoch in range(1, epochs + 1):
        prediction = model(context, a, codes, observed)
        loss = F.mse_loss(prediction, target)
        _step(opt, loss)
        _progress(loss, epoch, epochs, "Infer-M", history, label)
    encoder = model.encoder.eval().requires_grad_(False)
    embedding = encoder(context, a)
    if not torch.isfinite(embedding).all():
        raise ValueError("Non-finite graph embeddings. Check expression scaling.")
    return embedding.cpu(), encoder.cpu().state_dict()


def fit(
    data,
    *,
    patient_epochs=100,
    graph_epochs=200,
    infer_epochs=3,
    seed=102,
    device="cpu",
):
    """Fit one transductive model. Subtype labels enter only in the final stage."""
    if min(patient_epochs, graph_epochs, infer_epochs) < 1:
        raise ValueError("All epoch counts must be positive")
    started = perf_counter()
    history = []
    try:
        package_version = version("gesubnet")
    except PackageNotFoundError:
        package_version = "source"
    torch.manual_seed(seed)
    x = data.expression.to(device)
    log.info("[1/3] Patient-M")
    p, z = _patients(x, patient_epochs, history)
    idx = data.feature_index.to(device)
    observed = idx >= 0
    context = x.new_zeros(len(idx), len(x))
    context[observed] = x.T[idx[observed]]
    a = data.adjacency.to(device)
    # Independent graph initialization regardless of Patient-M epochs.
    torch.manual_seed(seed)
    log.info("[2/3] Graph-M")
    graph = _graph(context, a, graph_epochs, history)
    log.info("[3/3] Infer-M")
    embeddings, encoders = {}, {}
    for label in sorted(set(data.labels)):
        mask = torch.tensor([s == label for s in data.labels], device=device)
        embeddings[label], encoders[label] = _infer(
            graph, context, a, observed, mask, z, infer_epochs, label, history
        )
    return Result(
        p.cpu(),
        graph.cpu(),
        embeddings,
        encoders,
        data.adjacency,
        data.feature_index,
        data.features,
        data.genes,
        {
            "gesubnet_version": package_version,
            "torch_version": str(torch.__version__),
            "training_seconds": round(perf_counter() - started, 3),
            "dataset": data.name,
            "samples": len(x),
            "seed": seed,
            "patient_epochs": patient_epochs,
            "graph_epochs": graph_epochs,
            "graph_epochs_run": sum(h["stage"] == "Graph-M" for h in history),
            "infer_epochs": infer_epochs,
            "device": str(device),
        },
        history=history,
    )
