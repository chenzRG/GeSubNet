# Training and network export

## Training options

Choose either `--dataset` or `--data-dir` and provide `--output`. The following options apply to both input modes.

| Option | Default | Purpose |
| --- | ---: | --- |
| `--patient-epochs` | 100 | Train the patient autoencoder |
| `--graph-epochs` | 200 | Train the graph encoder and link classifier |
| `--infer-epochs` | 200 | Fine-tune the graph encoder for each subtype |
| `--device` | `cpu` | Run on `cpu` or `cuda` |
| `--seed` | 102 | Set the random seed |
| `--threshold` | 0.5 | Export scores at or above this value, from 0 to 1 |

## Read the networks

| Output | Contents |
| --- | --- |
| `summary.json` | Training settings, counts, and the mapping from original subtype labels to filenames |
| `network_*.csv` | One ranked edge list per subtype, with each undirected pair listed once |
| `nodes.csv` | Network genes and their corresponding expression features |
| `config.json` | Package and PyTorch versions, cohort, device, seed, epoch counts, cutoff and training time |
| `training_history.csv` | Stage, subtype (Infer-M only), epoch and loss |
| `model.pt` | Trained model, subtype-specific encoder weights, and gene embeddings |

Each network row contains `source`, `target`, `score`, and `prior`. Higher scores indicate stronger model support for a link. Filter for `prior=False` to examine candidate interactions absent from the input network. Scores are uncalibrated and do not establish causality.

Patient-M records sample-weighted mean reconstruction and quantization loss per epoch. Graph-M records binary cross-entropy. Infer-M records expression MSE per subtype. Compare losses within each stage.

## Compare scores across subtypes

For a trusted training directory, export another cutoff without retraining.

```bash
gesubnet export --model runs/brca --output runs/brca_all --threshold 0
```

The new directory contains network tables, node mapping and summary. The original checkpoint stays in the training directory.


Use `--threshold 0` to retain the same pairs in every file. Join files by `source` and `target` because rows are sorted by score independently for each subtype. A missing row in a thresholded export means that its score fell below the cutoff. Use `Result.load` to recover scores from the fitted model without training again.

## How the three stages interact

1. **Patient-M** uses a vector-quantized autoencoder (VQ-VAE) to learn a discrete representation of each sample from the full expression matrix. This stage uses no subtype labels.
2. **Graph-M** trains a graph neural network on expression features and the prior network. A link classifier learns to distinguish known interactions from sampled absent pairs using the similarity of gene embeddings.
3. **Infer-M** starts each subtype from a separate copy of the pretrained graph encoder. It freezes Patient-M and the link classifier, masks samples outside the subtype, and updates only the graph encoder to reconstruct the subtype's measured expression profiles. The frozen classifier then scores every gene pair in the panel.

For subtype $s$, Infer-M reconstructs the expression matrix using the patient and gene embeddings.

```math
\hat{X}_s = Z_{p,s} Z_{g,s}^{\mathsf{T}}
```

Rows of $Z_{p,s}$ represent samples, and rows of $Z_{g,s}$ represent measured genes. Infer-M minimizes the mean squared error between the reconstructed and observed expression values.

Patient-M uses a batch size of 32, a 32-entry codebook and 32 latent coordinates. Graph-M and Infer-M use the full graph. Their decoder aggregates element-wise products of unit-length gene embeddings into a scaled cosine score. Infer-M excludes unmeasured genes from reconstruction but retains them in the network.

[Prepare a custom cohort](custom-data.md) · [Python API](../README.md#python-api)
