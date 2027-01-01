import tempfile
import unittest
from pathlib import Path

import torch

from gesubnet import load_dataset, load_directory


class BundledData(unittest.TestCase):
    def test_cohorts(self):
        for name, samples, labels, nodes, mapped, edges in (
            ("BRCA", 638, 5, 143, 101, 868),
            ("GBM", 416, 5, 72, 57, 203),
            ("LGG", 451, 3, 88, 65, 345),
            ("OV", 291, 4, 66, 34, 159),
        ):
            with self.subTest(name=name):
                data = load_dataset(name)
                self.assertEqual(tuple(data.expression.shape), (samples, 11327))
                self.assertEqual(len(set(data.labels)), labels)
                self.assertEqual(len(data.genes), nodes)
                self.assertTrue((data.adjacency.sum(1) > 0).all())
                self.assertEqual(int((data.feature_index >= 0).sum()), mapped)
                self.assertEqual(int(data.adjacency.sum()), 2 * edges)
                self.assertTrue(torch.equal(data.adjacency, data.adjacency.T))


class CustomData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.write(
            "expression", "gene,01,02,03,04\nA,1,2,-2,-1\nB,-1,-2,1,2\nC,1,-1,2,-2\n"
        )
        self.write("labels", "sample,subtype\n04,y\n03,y\n02,x\n01,x\n")
        self.write("edges", "source,target\nA,B\nB,C\nB,A\n")

    def write(self, name, text):
        (self.root / f"{name}.csv").write_text(text, encoding="utf-8")

    def test_remove_isolates_preserves_order_and_ids(self):
        self.write("nodes", "gene,feature\nC,C\nunused,\nA,A\nB,B\n")
        data = load_directory(self.root)
        self.assertEqual(data.genes, ["C", "A", "B"])
        self.assertEqual(data.feature_index.tolist(), [2, 0, 1])
        self.assertEqual(data.adjacency.tolist(), [[0, 0, 1], [0, 0, 1], [1, 1, 0]])

    def test_ids_and_duplicate_edges(self):
        data = load_directory(self.root)
        self.assertEqual(data.labels, ["x", "x", "y", "y"])
        self.assertEqual(data.adjacency.sum().item(), 4)

    def test_missing_mapping(self):
        self.write("edges", "source,target\nA,D\nB,D\n")
        with self.assertRaisesRegex(ValueError, "mapping"):
            load_directory(self.root)

    def test_bad_labels(self):
        self.write("labels", "sample,subtype\n01,x\n02,y\n")
        with self.assertRaisesRegex(ValueError, "subtype"):
            load_directory(self.root)

    def test_duplicate_sample(self):
        self.write("expression", "gene,01,01\nA,1,2\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_directory(self.root)

    def test_label_spaces_never_create_extra_subtypes(self):
        self.write("labels", "sample,subtype\n01, x\n02,x\n03,y\n04,y\n")
        with self.assertRaisesRegex(ValueError, "whitespace"):
            load_directory(self.root)

    def test_transposed_expression(self):
        self.write(
            "expression", "sample,A,B,C\n01,1,-1,1\n02,2,-2,-1\n03,-2,1,2\n04,-1,2,-2\n"
        )
        with self.assertRaisesRegex(ValueError, "transposed"):
            load_directory(self.root)

    def test_invalid_expression(self):
        for value in ("", "inf", "NaN", "unknown"):
            with self.subTest(value=value):
                self.write("expression", f"gene,01,02,03,04\nA,1,2,3,{value}\n")
                with self.assertRaisesRegex(ValueError, "finite|numeric"):
                    load_directory(self.root)

    def test_single_sample_warning(self):
        self.write("labels", "sample,subtype\n01,x\n02,y\n03,y\n04,y\n")
        with self.assertWarnsRegex(UserWarning, "one sample"):
            load_directory(self.root)

    def test_low_coverage_warning(self):
        self.write("nodes", "gene,feature\nA,A\nB,\nC,\n")
        with self.assertWarnsRegex(UserWarning, "half"):
            load_directory(self.root)
