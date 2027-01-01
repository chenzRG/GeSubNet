# Training and network export

## Bundled models

Use `gesubnet export --dataset BRCA --output runs/brca` to export the fitted networks for that cohort. Use `gesubnet train` to fit new weights. A custom cohort needs its own training run because the graph encoder takes a column for each sample.

The packaged checkpoints use seed 102, 100 Patient-M epochs and 3 Infer-M epochs. These CPU commands use the same training settings. Run them from a fresh working directory.

```bash
gesubnet train --dataset BRCA --graph-epochs 51 --output runs/brca_fit
gesubnet train --dataset GBM --output runs/gbm_fit
gesubnet train --dataset LGG --output runs/lgg_fit
gesubnet train --dataset OV --graph-epochs 118 --output runs/ov_fit
```

The shorter Graph-M limits for BRCA and OV reduce the number of predicted edges before subtype adaptation. The classifier cutoff remains 0.5 for all cohorts.

## Training options

Choose either `--dataset` or `--data-dir` and provide `--output`. The following options apply to both input modes.

| Option | Default | Purpose |
| --- | ---: | --- |
| `--patient-epochs` | 100 | Train the patient autoencoder |
| `--graph-epochs` | 200 | Maximum epochs for the graph encoder and link classifier |
| `--infer-epochs` | 3 | Fine-tune the graph encoder for each subtype |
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

Each network row contains `source`, `target`, `score`, and `prior`. Higher scores indicate stronger model support for a link. Filter for `prior=False` to examine candidate interactions absent from the input network. Use the scores to rank candidates within a network.

The tool uses Adam with learning rates of 0.0001 for Patient-M, 0.01 for Graph-M and 0.003 for Infer-M. Graph-M centers the initial classifier at the median pair similarity. Graph-M trains on all unordered gene pairs. Starting at epoch 15, the tool stops this stage when at least half of the prior edges reach a score of 0.5. This training heuristic limits adaptation to the prior. `graph_epochs_run` records the actual epoch count. The exported networks use the cutoff from Section 3.2 by default.

Patient-M records sample-weighted mean reconstruction and quantization loss per epoch. Graph-M records binary cross-entropy. Infer-M records expression MSE per subtype. Compare losses within each stage.

## Compare scores across subtypes

To compare all pairs from the BRCA training run above, export the saved model at a cutoff of zero.

```bash
gesubnet export --model runs/brca_fit --output runs/brca_all --threshold 0
```

The new directory contains the same pairs for every subtype. Join files by `source` and `target` because rows are sorted by score independently for each subtype. A missing row in a thresholded export means that its score fell below the cutoff. Use `Result.load` to recover scores from the fitted model without training again.

## How the three stages interact

1. **Patient-M** uses a vector-quantized autoencoder (VQ-VAE) to learn a discrete representation of each sample from the full expression matrix. This stage uses no subtype labels.
2. **Graph-M** trains a graph neural network on expression features and the prior network. A link classifier learns to distinguish known interactions from all other pairs in the panel using the similarity of gene embeddings.
3. **Infer-M** starts each subtype from a separate copy of the pretrained graph encoder. The encoder uses the full cohort as input. Only samples from the selected subtype contribute to its reconstruction loss. Patient-M and the link classifier stay fixed while the encoder updates. The classifier then scores each gene pair and keeps scores of 0.5 or higher by default.

For subtype $s$, Infer-M reconstructs the expression matrix using the patient and gene embeddings.

```math
\hat{X}_s = Z_{p,s} Z_{g,s}^{\mathsf{T}}
```

Rows of $Z_{p,s}$ represent samples, and rows of $Z_{g,s}$ represent measured genes. Infer-M minimizes the mean squared error between the reconstructed and observed expression values.

Patient-M uses a batch size of 32, a 32-entry codebook and 32 latent coordinates. Graph-M and Infer-M use the full graph. Their decoder aggregates element-wise products of unit-length gene embeddings into a scaled cosine score. Infer-M excludes unmeasured genes from reconstruction but retains them in the network.

[Prepare a custom cohort](custom-data.md) · [Python API](../README.md#python-api)
