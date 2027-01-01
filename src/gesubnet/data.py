"""Load a gene-by-sample matrix and an undirected prior with explicit identifiers."""

import csv
import warnings
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from zipfile import Path as ZipPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

DATASETS = ("BRCA", "GBM", "LGG", "OV")


@dataclass
class Dataset:
    name: str
    expression: torch.Tensor  # samples x features
    features: list[str]
    samples: list[str]
    labels: list[str]
    genes: list[str]
    feature_index: torch.Tensor  # -1 marks unmeasured nodes
    adjacency: torch.Tensor


def write_example(directory):
    """Copy the three synthetic CSV files to a new directory and return its path."""
    source = files("gesubnet.example")
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    for name in ("expression.csv", "labels.csv", "edges.csv"):
        (path / name).write_bytes(source.joinpath(name).read_bytes())
    return path


def _load(root, name):
    def table(file, columns=None):
        with (root / file).open("r", encoding="utf-8-sig") as stream:
            header = next(csv.reader(stream), [])
            if (
                not header
                or len(header) != len(set(header))
                or (columns and header != columns)
            ):
                raise ValueError(
                    f"Invalid or duplicate columns in {file}, expected {columns or 'unique identifiers'}"
                )
            frame = pd.read_csv(
                stream,
                names=header,
                dtype=({header[0]: str} if columns is None else str),
                keep_default_na=False,
            )
            if not isinstance(frame.index, pd.RangeIndex) or frame.empty:
                raise ValueError(f"Malformed or empty {file}")
            return frame

    def identifiers(values, kind):
        if len(values) != len(set(values)) or any(
            not s.strip() or s != s.strip() for s in values
        ):
            raise ValueError(
                f"Expected unique nonempty {kind} without surrounding spaces"
            )
        return {s: i for i, s in enumerate(values)}

    matrix = table("expression.csv")
    features = matrix.iloc[:, 0].tolist()
    index = identifiers(features, "feature names")
    samples = matrix.columns[1:].tolist()
    identifiers(samples, "sample IDs")
    try:
        x = matrix.iloc[:, 1:].to_numpy(dtype=np.float32).T.copy()
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "expression.csv needs numeric values without missing entries"
        ) from exc
    if len(samples) < 2 or not np.isfinite(x).all() or not (x != x[0]).any():
        raise ValueError("Need finite expression and at least two distinct samples")
    lab = table("labels.csv", ["sample", "subtype"])
    identifiers(lab["sample"].tolist(), "label sample IDs")
    if set(lab["sample"]) == set(features) and set(features) != set(samples):
        raise ValueError(
            "expression.csv appears transposed. Put genes in rows and samples in columns."
        )
    if set(lab["sample"]) != set(samples) or not lab.subtype.str.strip().ne("").all():
        raise ValueError("Provide one subtype for each expression sample")
    if (lab.subtype != lab.subtype.str.strip()).any():
        raise ValueError(
            "Remove surrounding whitespace from subtype labels in labels.csv"
        )
    labels = lab.set_index("sample").loc[samples, "subtype"].tolist()
    edges = table("edges.csv", ["source", "target"])
    if (root / "nodes.csv").exists():
        nodes = table("nodes.csv", ["gene", "feature"])
        genes, mapped = nodes.gene.tolist(), nodes.feature.tolist()
    else:
        genes = mapped = sorted(set(edges.source) | set(edges.target))
    identifiers(genes, "network genes")
    # Appendix B.4 removes isolates before constructing the gene graph.
    endpoints = set(edges.source) | set(edges.target)
    keep = [i for i, gene in enumerate(genes) if gene in endpoints]
    if len(keep) < len(genes):
        genes = [genes[i] for i in keep]
        mapped = [mapped[i] for i in keep]
    positions = {gene: i for i, gene in enumerate(genes)}
    measured = identifiers([s for s in mapped if s], "mapped features")
    if not measured or not measured.keys() <= index.keys():
        raise ValueError(
            f"Check node mapping to expression features: {sorted(measured.keys() - index.keys())[:5]}"
        )
    idx = torch.tensor([index.get(s, -1) for s in mapped])
    if not x[:, idx[idx >= 0].numpy()].any():
        raise ValueError("Measured network nodes have no expression signal")
    if min(Counter(labels).values()) < 2:
        warnings.warn(
            "At least one subtype has only one sample. Check the subtype labels in labels.csv.",
            stacklevel=2,
        )
    if len(measured) * 2 < len(genes):
        warnings.warn(
            "Less than half of network genes have expression features. Check nodes.csv.",
            stacklevel=2,
        )
    if len(genes) > 2000:
        warnings.warn(
            f"{len(genes):,} nodes require {len(genes) ** 2 * 4 / 2**20:.1f} MiB for adjacency alone. Pair scoring can use much more memory. Consider a smaller panel.",
            stacklevel=2,
        )
    adj = torch.zeros(len(genes), len(genes))
    for a, b in edges.itertuples(index=False, name=None):
        if a not in positions or b not in positions or a == b:
            raise ValueError(f"Unknown node or self-loop: {a}, {b}")
        i, j = positions[a], positions[b]
        adj[i, j] = adj[j, i] = 1
    if adj.sum() == len(genes) * (len(genes) - 1):
        raise ValueError("Prior needs at least one absent pair as a negative example")
    return Dataset(
        name, torch.from_numpy(x), features, samples, labels, genes, idx, adj
    )


def load_directory(path):
    root = Path(path).resolve()
    return _load(root, root.name)


def load_dataset(name):
    name = name.upper()
    if name not in DATASETS:
        raise ValueError(f"Choose one of {DATASETS}")
    with ZipFile(Path(__file__).parent / "datasets" / f"{name}.zip") as archive:
        return _load(ZipPath(archive), name)
