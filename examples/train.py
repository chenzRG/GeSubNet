"""Train on the example cohort or a directory with the same CSV layout."""

import argparse
from pathlib import Path

from gesubnet import Result, fit, load_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).with_name("cohort")
    )
    parser.add_argument("--output", type=Path, default=Path("runs/example"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    data = load_directory(args.data_dir)
    fit(data).save(args.output, threshold=0)

    model = Result.load(args.output)
    for label in sorted(set(data.labels)):
        edges = model.network(label, threshold=0)
        print(f"Subtype {label} — top candidate interactions")
        print(edges.loc[~edges["prior"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
