import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CommandLine(unittest.TestCase):
    def test_pretrained_export(self):
        with tempfile.TemporaryDirectory() as work:
            command = [sys.executable, "-m", "gesubnet", "export",
                       "--dataset", "lgg", "--output", "out"]
            subprocess.run(command, cwd=work, check=True, capture_output=True)
            dest = Path(work) / "out"
            info = json.loads((dest / "summary.json").read_text())
            self.assertEqual(info["dataset"], "LGG")
            self.assertEqual(info["threshold"], 0.5)
            self.assertEqual(len(info["networks"]), 3)
            self.assertFalse((dest / "model.pt").exists())
            invalid = subprocess.run(command + ["--model", "other"], cwd=work, capture_output=True)
            self.assertEqual(invalid.returncode, 2)

    def test_installed_example(self):
        source = Path(__file__).resolve().parents[1] / "examples" / "cohort"
        with tempfile.TemporaryDirectory() as work:
            cmd = [sys.executable, "-m", "gesubnet", "example", "--output", "demo"]
            subprocess.run(cmd, cwd=work, check=True, capture_output=True)
            demo = Path(work) / "demo"
            for name in ("expression.csv", "labels.csv", "edges.csv"):
                self.assertEqual((demo / name).read_bytes(), (source / name).read_bytes())
            labels = demo / "labels.csv"
            labels.write_text("preserve", encoding="utf8")
            self.assertNotEqual(subprocess.run(cmd, cwd=work, capture_output=True).returncode, 0)
            self.assertEqual(labels.read_text(encoding="utf8"), "preserve")

    def test_train_from_outside_repository(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "cohort"
        with tempfile.TemporaryDirectory() as work:
            command = [
                sys.executable,
                "-m",
                "gesubnet",
                "train",
                "--data-dir",
                str(example),
                "--output",
                "out",
                "--patient-epochs",
                "2",
                "--graph-epochs",
                "3",
                "--threshold",
                "0",
            ]
            subprocess.run(command, cwd=work, check=True, capture_output=True)
            output = Path(work) / "out"
            networks = json.loads((output / "summary.json").read_text())["networks"]
            self.assertEqual(set(networks), {"A", "B"})
            for record in networks.values():
                self.assertEqual(record["edges"], 3)
                self.assertTrue((output / record["file"]).is_file())
            history = (output / "training_history.csv").read_text().splitlines()
            self.assertEqual(len(history), 1 + 2 + 3 + 2 * 3)
            self.assertEqual(history[0], "stage,subtype,epoch,loss")
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["infer_epochs"], 3)
            self.assertIn("torch_version", config)
            self.assertIn("training_seconds", config)
            export = [
                sys.executable,
                "-m",
                "gesubnet",
                "export",
                "--model",
                "out",
                "--output",
                "rescore",
                "--threshold",
                "0",
            ]
            subprocess.run(export, cwd=work, check=True, capture_output=True)
            dest = Path(work) / "rescore"
            self.assertFalse((dest / "model.pt").exists())
            for csv in output.glob("network_*.csv"):
                self.assertEqual(csv.read_bytes(), (dest / csv.name).read_bytes())
            duplicate = subprocess.run(
                export, check=False, cwd=work, capture_output=True
            )
            self.assertNotEqual(duplicate.returncode, 0)

    def test_validation_and_listing(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "cohort"
        with tempfile.TemporaryDirectory() as work:
            for arguments, expected in [
                (["validate", "--data-dir", str(example)], "samples=6"),
                (["datasets"], "BRCA"),
            ]:
                run = subprocess.run(
                    [sys.executable, "-m", "gesubnet", *arguments],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn(expected, run.stdout)
            self.assertFalse(list(Path(work).iterdir()))
