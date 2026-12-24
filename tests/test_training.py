import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from gesubnet import Result, fit, load_directory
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
        context[:, ~mask] = 0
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
        changed = x.T.clone()
        changed[:, ~mask] += 100
        repeated, _ = _infer(graph, changed, a, obs, mask, z, 10, "x")
        torch.testing.assert_close(emb, repeated, rtol=0, atol=0)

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
