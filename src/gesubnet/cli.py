"""Command-line entry points for GeSubNet."""

import argparse
import logging
from collections import Counter
from pathlib import Path

import torch

from . import DATASETS, Result, fit, load_dataset, load_directory, write_example


def _summary(data):
    return (
        f"{data.name}  samples={len(data.samples)}  features={len(data.features)}  "
        f"subtypes={len(set(data.labels))}  measured/genes={int((data.feature_index >= 0).sum())}/{len(data.genes)}  "
        f"prior_edges={int(data.adjacency.sum()) // 2}"
    )


def main():
    parser = argparse.ArgumentParser(prog="gesubnet")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("datasets", help="List bundled cohorts and dimensions")
    example = commands.add_parser("example", help="Copy the six-sample CSV example")
    example.add_argument("--output", type=Path, required=True, help="New input directory")
    validate = commands.add_parser("validate", help="Check inputs without training")
    train = commands.add_parser("train", help="Train and export subtype networks")
    export = commands.add_parser("export", help="Export a bundled or locally trained network")
    for command in (validate, train):
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--dataset", choices=DATASETS, type=str.upper)
        source.add_argument("--data-dir", type=Path)
    for command in (train, export):
        command.add_argument(
            "--output", required=True, type=Path, help="New output directory"
        )
        command.add_argument(
            "--threshold", type=float, default=0.5, help="Minimum score (default 0.5)"
        )
    model = export.add_mutually_exclusive_group(required=True)
    model.add_argument(
        "--dataset", choices=DATASETS, type=str.upper, help="Use a bundled checkpoint"
    )
    model.add_argument(
        "--model",
        type=Path,
        help="Training directory containing model.pt",
    )
    train.add_argument("--patient-epochs", type=int, default=100)
    train.add_argument("--graph-epochs", type=int, default=200, help="Maximum Graph-M epochs")
    train.add_argument("--infer-epochs", type=int, default=3)
    train.add_argument("--seed", type=int, default=102)
    train.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        if args.command == "example":
            print(f"Saved example inputs in {write_example(args.output)}")
            return
        if args.command == "datasets":
            for cohort in DATASETS:
                print(_summary(load_dataset(cohort)))
            return
        if args.command in ("train", "export"):
            if args.output.exists():
                parser.error("Output already exists. Choose a new directory.")
            if not 0 <= args.threshold <= 1:
                parser.error("Threshold must be between zero and one")
        if args.command == "export":
            result = (
                Result.pretrained(args.dataset) if args.dataset else Result.load(args.model)
            )
            result.export(args.output, args.threshold)
        else:
            data = (
                load_dataset(args.dataset)
                if args.dataset
                else load_directory(args.data_dir)
            )
            print(_summary(data), flush=True)
            if args.command == "validate":
                print("Samples per subtype", dict(sorted(Counter(data.labels).items())))
                return
            if args.device == "cuda" and not torch.cuda.is_available():
                parser.error("CUDA unavailable. Use --device cpu.")
            print(f"Training on {args.device} with seed {args.seed}", flush=True)
            result = fit(
                data,
                patient_epochs=args.patient_epochs,
                graph_epochs=args.graph_epochs,
                infer_epochs=args.infer_epochs,
                seed=args.seed,
                device=args.device,
            )
            result.save(args.output, args.threshold)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved {len(result.embeddings)} subtype networks in {args.output}")


if __name__ == "__main__":
    main()
