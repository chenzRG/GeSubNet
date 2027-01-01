# GeSubNet

**[Download Python (.whl)](https://github.com/chenzRG/GeSubNet/releases/download/v1.3.0/gesubnet-1.3.0-py3-none-any.whl)** · [v1.3.0 release notes](https://github.com/chenzRG/GeSubNet/releases/tag/v1.3.0)

**GeSubNet infers a gene interaction network for each known disease subtype.** It combines a cohort's gene expression profiles, sample-level subtype labels, and a prior gene interaction network. Each output network ranks undirected gene pairs, including candidate interactions absent from the prior.

[Paper · ICLR 2025](https://arxiv.org/abs/2410.13178) · [Installation](#installation) · [Quick start](#quick-start) · [Use your own data](#use-your-own-data) · [Read the results](#read-the-results) · [Python API](#python-api)

## How GeSubNet works

![Patient-M and Graph-M learn patient and gene embeddings, which Infer-M combines to generate subtype-specific networks.](docs/figures/gesubnet-overview.png)

**Figure 2.** Overview of GeSubNet from the [ICLR 2025 paper](https://arxiv.org/abs/2410.13178).

1. **Patient-M** uses a vector-quantized autoencoder (VQ-VAE) to learn a discrete representation of each sample from the full expression matrix. This stage uses no subtype labels.
2. **Graph-M** trains a graph neural network on expression features and the prior network. A link classifier learns to distinguish known interactions from all other pairs in the panel using the similarity of gene embeddings.
3. **Infer-M** starts each subtype from a separate copy of the pretrained graph encoder. The encoder uses the full cohort as input. Only samples from the selected subtype contribute to its reconstruction loss. Patient-M and the link classifier stay fixed while the encoder updates. The classifier then scores each gene pair and keeps scores of 0.5 or higher by default.

For subtype $s$, Infer-M reconstructs the expression matrix using the patient and gene embeddings.

```math
\hat{X}_s = Z_{p,s} Z_{g,s}^{\mathsf{T}}
```

Rows of $Z_{p,s}$ represent samples, and rows of $Z_{g,s}$ represent measured genes. Infer-M minimizes the mean squared error between the reconstructed and observed expression values.

## Installation

Use Python 3.10 or newer in a virtual environment. The wheel includes all four cohorts and their trained models. Install it from your download directory.

```bash
python -m pip install ./gesubnet-1.3.0-py3-none-any.whl
```

To install from source, run `python -m pip install .` in the repository root. GeSubNet uses the CPU by default. For GPU training, install a CUDA-enabled build of [PyTorch](https://pytorch.org/get-started/locally/) and add `--device cuda` to the training command.

## Quick start

### Export a trained cohort

```bash
gesubnet export --dataset LGG --output runs/lgg
```

This writes the three LGG subtype networks without training or downloading any files. Open `runs/lgg/summary.json` to match each subtype to its CSV. Substitute `BRCA`, `GBM` or `OV` to export another cohort. Each checkpoint uses the sample layout of its own training cohort.

### Generate two networks from six samples

```bash
gesubnet example --output demo
gesubnet validate --data-dir demo
gesubnet train --data-dir demo --output runs/demo
```

Open `runs/demo/summary.json` to find the networks for subtypes A and B. The default cutoff is 0.5, as in Section 3.2 of the paper. To inspect all three pairs, including G1–G3, run `gesubnet export --model runs/demo --output runs/all_pairs --threshold 0`.

### Train on a cancer cohort

```bash
gesubnet datasets
gesubnet train --dataset BRCA --output runs/brca
```

The second command trains on the breast cancer cohort and exports five networks. Choose a new output directory for each run.

Patient-M uses a shared panel of 11,327 expression features across the four TCGA cohorts. Graph-M scores pairs within each cohort’s network panel. Infer-M fits expression only for panel genes with a measured feature.

| Dataset | Cancer type | Samples | Subtypes | Measured / total network genes | Prior edges |
| --- | --- | ---: | ---: | ---: | ---: |
| BRCA | Breast invasive carcinoma | 638 | 5 | 101 / 143 | 868 |
| GBM | Glioblastoma multiforme | 416 | 5 | 57 / 72 | 203 |
| LGG | Brain lower grade glioma | 451 | 3 | 65 / 88 | 345 |
| OV | Ovarian serous cystadenocarcinoma | 291 | 4 | 34 / 66 | 159 |

See [dataset sources, sample counts and reuse terms](docs/datasets.md).

## Use your own data

Run `gesubnet example --output my_cohort` to create a [CSV template](examples/cohort/). Replace the three files with your cohort data. Use UTF-8 encoding and preserve the column headers.

| File | Required columns | Meaning |
| --- | --- | --- |
| [expression.csv](examples/cohort/expression.csv) | `gene,S01,S02,...` | Normalized expression, one row per feature and one column per sample |
| [labels.csv](examples/cohort/labels.csv) | `sample,subtype` | One known subtype per sample, matched by ID |
| [edges.csv](examples/cohort/edges.csv) | `source,target` | Undirected prior interactions between genes |
| `nodes.csv` (optional) | `gene,feature` | Map network IDs to expression rows |

By default, edge endpoints define the network panel. Expression features outside the panel contribute to Patient-M only. See the [custom data guide](docs/custom-data.md) for ID matching, missing measurements and input validation.

```bash
gesubnet validate --data-dir my_cohort
gesubnet train --data-dir my_cohort --output runs/my_cohort
gesubnet export --model runs/my_cohort --output runs/filtered --threshold 0.7
```

Use `--threshold 0` for all pairs or keep the default cutoff of 0.5. The [training reference](docs/training.md) covers epoch counts, random seeds, score interpretation and output files.

## Read the results

Training writes all files below. Exporting a checkpoint writes the network CSVs, node mapping and summary.

| Output | Contents |
| --- | --- |
| `summary.json` | Training settings, counts, and the mapping from original subtype labels to filenames |
| `network_*.csv` | One ranked edge list per subtype, with each undirected pair listed once |
| `nodes.csv` | Network genes and their corresponding expression features |
| `config.json` | Training parameters, software versions and elapsed training time |
| `training_history.csv` | Per-epoch losses for all stages and subtypes |
| `model.pt` | Trained model, subtype-specific encoder weights, and gene embeddings |

Each network row contains `source`, `target`, `score`, and `prior`. Higher scores indicate stronger model support for a link. Filter for `prior=False` to examine candidate interactions absent from the input network. Use the scores to prioritize pairs for follow-up. To compare the same pairs across subtypes, export with `--threshold 0` and match rows by `source` and `target`.

## Python API

Read a network from the installed package.

```python
from gesubnet import Result

model = Result.pretrained("LGG")
subtype = sorted(model.embeddings)[0]
print(subtype, model.network(subtype).head())
```

Train on the example inputs from [Quick start](#quick-start). For your own data, replace `"demo"` with the input directory. For a bundled cohort, use `load_dataset("BRCA")`. See the [API reference](docs/api.md) for all parameters.

```python
from gesubnet import fit, load_dataset, load_directory

data = load_directory("demo")
model = fit(data, seed=102, device="cpu")
model.save("runs/python_cohort")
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
| [checkpoints](src/gesubnet/checkpoints/) | Fitted models for the four bundled TCGA cohorts |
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
