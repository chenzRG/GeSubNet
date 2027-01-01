"""Portable fitted model and named, undirected network export."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch

from .data import DATASETS
from .models import GraphM, PatientM


@dataclass
class Result:
    patient: PatientM
    graph: GraphM
    embeddings: dict
    encoders: dict
    adjacency: torch.Tensor
    feature_index: torch.Tensor
    features: list
    genes: list
    config: dict
    history: list = field(default_factory=list)

    @torch.no_grad()
    def network(self, subtype, threshold=0.5):
        """Score each unordered pair once, retaining scores >= threshold."""
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between zero and one")
        pairs = torch.triu_indices(len(self.genes), len(self.genes), 1)
        scores = self.graph.decode(self.embeddings[str(subtype)], pairs).sigmoid()
        keep = scores >= threshold
        i, j = pairs[:, keep]
        return pd.DataFrame(
            {
                "source": [self.genes[k] for k in i.tolist()],
                "target": [self.genes[k] for k in j.tolist()],
                "score": scores[keep].numpy(),
                "prior": self.adjacency[i, j].bool().numpy(),
            }
        ).sort_values("score", ascending=False, kind="stable", ignore_index=True)

    def save(self, path, threshold=0.5):
        path = Path(path)
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between zero and one")
        path.mkdir(parents=True, exist_ok=False)
        state = dict(
            vars(self),
            patient=self.patient.state_dict(),
            graph=self.graph.state_dict(),
            version=2,
        )
        torch.save(state, path / "model.pt")
        settings = dict(self.config, threshold=threshold)
        (path / "config.json").write_text(
            json.dumps(settings, indent=2) + "\n", encoding="utf-8"
        )
        if self.history:
            pd.DataFrame(self.history).to_csv(
                path / "training_history.csv", index=False
            )
        self._write_networks(path, threshold)

    def export(self, path, threshold=0.5):
        """Write network tables and summary without copying the checkpoint."""
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between zero and one")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        self._write_networks(path, threshold)

    def _write_networks(self, path, threshold):
        mapping = [
            self.features[i] if i >= 0 else "" for i in self.feature_index.tolist()
        ]
        pd.DataFrame({"gene": self.genes, "feature": mapping}).to_csv(
            path / "nodes.csv", index=False
        )
        networks = {}
        for i, label in enumerate(self.embeddings):
            frame = self.network(label, threshold)
            file = f"network_{i:03d}.csv"
            frame.to_csv(path / file, index=False)
            networks[label] = {"file": file, "edges": len(frame)}
        summary = dict(
            self.config,
            features=len(self.features),
            nodes=len(self.genes),
            measured=int((self.feature_index >= 0).sum()),
            threshold=threshold,
            networks=networks,
        )
        (path / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def pretrained(cls, dataset):
        """Load the packaged model for one TCGA cohort."""
        name = dataset.upper()
        if name not in DATASETS:
            raise ValueError(f"Choose one of {DATASETS}")
        result = cls.load(Path(__file__).parent / "checkpoints" / name)
        if result.config["dataset"] != name:
            raise ValueError(f"Incorrect checkpoint for {name}")
        return result

    @classmethod
    def load(cls, path):
        state = torch.load(
            Path(path) / "model.pt", map_location="cpu", weights_only=True
        )
        if state.pop("version") != 2:
            raise ValueError(
                "Unsupported checkpoint version. Retrain with the current three-stage model."
            )
        for key, module in (
            ("patient", PatientM(len(state["features"]))),
            ("graph", GraphM(state["config"]["samples"])),
        ):
            module.load_state_dict(state[key])
            state[key] = module.eval().requires_grad_(False)
        return cls(**state)
