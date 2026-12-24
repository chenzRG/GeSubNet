# GeSubNet

**GeSubNet infers a gene interaction network for each known disease subtype.** It combines a cohort's gene expression profiles, sample-level subtype labels, and a prior gene interaction network. Each output network ranks undirected gene pairs, including candidate interactions absent from the prior.

[Paper · ICLR 2025](https://arxiv.org/abs/2410.13178) · [Installation](#installation) · [Quick start](#quick-start) · [Your own data](#train-on-your-own-data) · [Outputs](#read-the-networks) · [Python API](#python-api)

## How GeSubNet works

![Patient-M and Graph-M learn patient and gene embeddings, which Infer-M combines to generate subtype-specific networks.](docs/figures/gesubnet-overview.png)

**Figure 2.** Overview of GeSubNet from the [ICLR 2025 paper](https://arxiv.org/abs/2410.13178).

1. **Patient-M** uses a vector-quantized autoencoder (VQ-VAE) to learn a discrete representation of each sample from the full expression matrix. This stage uses no subtype labels.
2. **Graph-M** trains a graph neural network on expression features and the prior network. A link classifier learns to distinguish known interactions from sampled absent pairs using the similarity of gene embeddings.
3. **Infer-M** starts each subtype from a separate copy of the pretrained graph encoder. It freezes Patient-M and the link classifier, masks samples outside the subtype, and updates only the graph encoder to reconstruct the subtype's measured expression profiles. The frozen classifier then scores every gene pair in the panel.

For subtype $s$, Infer-M reconstructs the expression matrix using the patient and gene embeddings.

```math
\hat{X}_s = Z_{p,s} Z_{g,s}^{\mathsf{T}}
```

Rows of $Z_{p,s}$ represent samples, and rows of $Z_{g,s}$ represent measured genes. Infer-M minimizes the mean squared error between the reconstructed and observed expression values.

## Installation

Use **Python 3.10 or newer**. Download the source and run the following commands from the directory containing `pyproject.toml`. A virtual environment is recommended.

```bash
python -m pip install .
gesubnet train --help
```

The package depends on PyTorch 2.6 or newer, NumPy, and pandas. CPU training works out of the box. For GPU training, install a CUDA-enabled build of [PyTorch](https://pytorch.org/get-started/locally/) and pass `--device cuda` to the training command.

## Quick start

Train on the bundled breast cancer cohort and export five subtype networks.

```bash
gesubnet datasets
gesubnet train --dataset BRCA --output runs/brca
```

Open `runs/brca/summary.json` to find the network file for each subtype. Choose a **new output directory** for every run. GeSubNet will create it and will refuse to overwrite an existing directory.

The following TCGA cohorts are included in the installation. Each contains 11,327 expression features and a smaller panel of network genes.

| Dataset | Cancer type | Samples | Subtypes | Measured / total network genes | Prior edges |
| --- | --- | ---: | ---: | ---: | ---: |
| BRCA | Breast invasive carcinoma | 638 | 5 | 102 / 146 | 868 |
| GBM | Glioblastoma multiforme | 416 | 5 | 74 / 102 | 203 |
| LGG | Brain lower grade glioma | 451 | 3 | 71 / 103 | 345 |
| OV | Ovarian serous cystadenocarcinoma | 291 | 4 | 55 / 109 | 159 |

See [dataset sources, sample counts and reuse terms](docs/datasets.md).

## Train on your own data

Start with the [six-sample synthetic cohort](examples/cohort/). Run this command from the repository root to generate two networks with all three gene pairs in each file.

```bash
gesubnet train --data-dir examples/cohort --output runs/example --threshold 0
```

To use your own cohort, copy the example files into `my_cohort/` and replace their contents. Use UTF-8 CSV files with headers.

| File | Required columns | Meaning |
| --- | --- | --- |
| [expression.csv](examples/cohort/expression.csv) | `gene,S01,S02,...` | Normalized expression, one row per feature and one column per sample |
| [labels.csv](examples/cohort/labels.csv) | `sample,subtype` | One known subtype per sample, matched by ID |
| [edges.csv](examples/cohort/edges.csv) | `source,target` | Undirected prior interactions between genes |
| `nodes.csv` (optional) | `gene,feature` | Map network IDs to expression rows or include isolated genes |

By default, edge endpoints define the network panel. Expression features outside the panel contribute to Patient-M only. See the [custom data guide](docs/custom-data.md) for ID matching, missing measurements and input validation.

```bash
gesubnet validate --data-dir my_cohort
gesubnet train --data-dir my_cohort --output runs/my_cohort
gesubnet export --model runs/my_cohort --output runs/filtered --threshold 0.7
```

Use `--threshold 0` for all pairs or keep the default cutoff of 0.5. The [training reference](docs/training.md) covers epoch counts, random seeds, score interpretation and output files.

## Read the networks

| Output | Contents |
| --- | --- |
| `summary.json` | Training settings, counts, and the mapping from original subtype labels to filenames |
| `network_*.csv` | One ranked edge list per subtype, with each undirected pair listed once |
| `nodes.csv` | Network genes and their corresponding expression features |
| `config.json` | Training parameters, software versions and elapsed training time |
| `training_history.csv` | Per-epoch losses for all stages and subtypes |
| `model.pt` | Trained model, subtype-specific encoder weights, and gene embeddings |

Each network row contains `source`, `target`, `score`, and `prior`. Higher scores indicate stronger model support for a link. Filter for `prior=False` to examine candidate interactions absent from the input network. Scores are uncalibrated and do not establish causality.

## Python API

See the [API reference](docs/api.md) for parameters and return values. Load checkpoints only from trusted sources.

Train on the synthetic cohort and save the fitted model. Replace `examples/cohort` with your own directory to use custom data. To use a bundled cohort, replace `load_directory("examples/cohort")` with `load_dataset("BRCA")`.

```python
from gesubnet import fit, load_dataset, load_directory

data = load_directory("examples/cohort")
model = fit(data, seed=102, device="cpu")
model.save("runs/python_cohort", threshold=0)
```

Change the export threshold or inspect candidate edges without retraining. Pass the output **directory** to `Result.load` and the original subtype label to `network`.

```python
from gesubnet import Result

model = Result.load("runs/python_cohort")
edges = model.network("A", threshold=0)
candidates = edges.loc[~edges["prior"]]
print(candidates.head(10))
candidates.to_csv("runs/python_cohort/candidates_A.csv", index=False)
```

The graph encoder uses the training cohort's sample layout. Train a new model when you change cohorts.

## Repository guide

| Directory | Contents |
| --- | --- |
| [src/gesubnet](src/gesubnet/) | Python API, [model components](src/gesubnet/models/), training, data loaders and export |
| [examples](examples/) | [Runnable Python example](examples/train.py) and synthetic CSV inputs |
| [docs](docs/) | Data preparation and training guides |
| [tests](tests/) | Data, training, checkpoint and command-line tests |

Run `python examples/train.py --output runs/python_example` to train on the synthetic cohort and print candidate edges. See [Contributing](CONTRIBUTING.md) for development setup and testing.

## License

The GeSubNet software is available under the [MIT License](LICENSE). The [bundled datasets](docs/datasets.md#terms-of-use) retain their source terms.

## Citation

If you use GeSubNet in your research, please cite the [ICLR 2025 paper](https://arxiv.org/abs/2410.13178).

```bibtex
@inproceedings{yang2025gesubnet,
  title     = {GeSubNet: Gene Interaction Inference for Disease Subtype Network Generation},
  author    = {Ziwei Yang and Zheng Chen and Xin Liu and Rikuto Kotoge and Peng Chen and Yasuko Matsubara and Yasushi Sakurai and Jimeng Sun},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  year      = {2025}
}
```
