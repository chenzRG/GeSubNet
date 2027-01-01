import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from gesubnet import DATASETS, Result, fit, load_dataset, load_directory
from gesubnet.models import InferM
from gesubnet.train import _graph, _infer, _patients


class Training(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for file in (Path(__file__).resolve().parents[1] / "examples" / "cohort").glob(
            "*.csv"
        ):
            (self.root / file.name).write_bytes(file.read_bytes())

    def test_infer_updates_only_subtype_encoder(self):
        torch.manual_seed(102)
        data = load_directory(self.root)
        x, a = data.expression[:, :3], data.adjacency
        patient, z = _patients(x, 2)
        graph = _graph(x.T, a, 3)
        before = {k: v.clone() for k, v in graph.state_dict().items()}
        frozen = {k: v.clone() for k, v in patient.state_dict().items()}
        obs = torch.tensor([True, True, False])
        mask = torch.tensor([label == "A" for label in data.labels])
        context = x.T.clone()
        model = InferM(graph)
        codes = z[mask].clone().requires_grad_(True)
        prediction = model(context, a, codes, obs)
        torch.testing.assert_close(prediction, codes @ graph(context, a)[obs].T)
        prediction.sum().backward()
        self.assertIsNone(codes.grad)
        emb, state = _infer(graph, x.T, a, obs, mask, z, 10, "x")
        for k, v in before.items():
            self.assertTrue(torch.equal(graph.state_dict()[k], v))
        for k, v in frozen.items():
            self.assertTrue(torch.equal(patient.state_dict()[k], v))
        for part in ("layers", "node", "edge", "struct_proj"):
            self.assertTrue(
                any(
                    not torch.equal(v, before["encoder." + k])
                    for k, v in state.items()
                    if k.startswith(part)
                )
            )
        model.encoder.load_state_dict(state)
        torch.testing.assert_close(model.encoder(context, a), emb)
        changed = z.clone()
        changed[~mask] += 100
        repeated, _ = _infer(graph, x.T, a, obs, mask, changed, 10, "x")
        torch.testing.assert_close(emb, repeated, rtol=0, atol=0)

    def test_default_cutoff_includes_ties(self):
        from unittest.mock import Mock

        graph = Mock()
        graph.decode.return_value = torch.tensor([-1.0, 0.0, 1.0])
        result = Result(
            None, graph, {"A": torch.zeros(3, 32)}, {}, torch.zeros(3, 3),
            torch.arange(3), list("XYZ"), list("XYZ"), {},
        )
        network = result.network("A")
        self.assertEqual(list(zip(network.source, network.target)), [("Y", "Z"), ("X", "Z")])
        self.assertEqual(network.score.min(), 0.5)

    def test_equal_scores_keep_pair_order_across_cutoffs(self):
        from unittest.mock import Mock

        graph = Mock()
        graph.decode.return_value = torch.arange(45).remainder(3).float() - 1
        genes = [str(k) for k in range(10)]
        result = Result(
            None, graph, {"A": torch.zeros(10, 32)}, {}, torch.zeros(10, 10),
            torch.arange(10), genes, genes, {},
        )
        scores = result.network("A", threshold=0)
        pd.testing.assert_frame_equal(
            result.network("A"), scores[scores.score >= 0.5].reset_index(drop=True)
        )

    def test_train_and_reload(self):
        (self.root / "nodes.csv").write_text("gene,feature\nG3,\nG1,G1\nG2,G2\n")
        data = load_directory(self.root)
        self.assertEqual(data.feature_index.tolist(), [-1, 0, 1])
        model = fit(data, patient_epochs=2, graph_epochs=3, infer_epochs=5)
        self.assertTrue(all(not p.requires_grad for p in model.graph.parameters()))
        self.assertFalse(torch.equal(model.embeddings["A"], model.embeddings["B"]))
        out = self.root / "fit"
        model.save(out, threshold=0)
        with self.assertRaises(FileExistsError):
            model.save(out)
        restored = Result.load(out)
        info = json.loads((out / "summary.json").read_text())
        for label, meta in info["networks"].items():
            scores = restored.network(label, 0)
            self.assertEqual(len(scores), 3)
            self.assertEqual(scores.prior.sum(), 2)
            pd.testing.assert_frame_equal(
                scores, model.network(label, 0), check_exact=True
            )
            pd.testing.assert_frame_equal(
                scores, pd.read_csv(out / meta["file"]), check_dtype=False
            )

class BundledModels(unittest.TestCase):
    def test_checkpoint_alignment(self):
        with self.assertRaises(ValueError):
            Result.pretrained("unknown")
        for name in DATASETS:
            with self.subTest(dataset=name):
                data = load_dataset(name)
                model = Result.pretrained(name)
                self.assertEqual(model.genes, data.genes)
                self.assertEqual(model.features, data.features)
                self.assertTrue(torch.equal(model.adjacency, data.adjacency))
                self.assertTrue(torch.equal(model.feature_index, data.feature_index))
                self.assertEqual(set(model.embeddings), set(data.labels))
                self.assertEqual(model.config["samples"], len(data.samples))
                for label in model.embeddings:
                    frame = model.network(label)
                    self.assertGreater(len(frame), 0)
                    self.assertTrue(frame.score.between(0.5, 1).all())
                    self.assertFalse(frame.duplicated(["source", "target"]).any())
