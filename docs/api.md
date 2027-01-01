# Python API

Install [GeSubNet](../README.md#installation) and import the public functions from `gesubnet`.

```python
from gesubnet import DATASETS, Result, fit, load_directory, write_example

print(DATASETS)
directory = write_example("api_demo")
data = load_directory(directory)
print(data.expression.shape, data.genes)
model = fit(data, seed=102)
model.save("runs/api")
```

## Load data

- `write_example(directory)` writes three synthetic CSV files to a new directory and returns its path.
- `load_dataset(name)` reads a [bundled cohort](datasets.md), for example `load_dataset("OV")`.
- `load_directory(path)` validates [custom CSV files](custom-data.md) and returns a `Dataset` with the same layout.

The in-memory expression tensor has shape **samples × features**. The input CSV has features in rows. The sample IDs and subtype labels follow the order of the tensor rows. The adjacency matrix follows `data.genes`. Each `data.feature_index` entry points to an expression column or equals -1 for an unmeasured gene.

## Bundled checkpoints

`Result.pretrained("LGG")` loads a fitted model on CPU. Choose `BRCA`, `GBM`, `LGG` or `OV`. Each model contains the panel, patient and graph models, and the subtype encoders and embeddings.

```python
from gesubnet import Result

result = Result.pretrained("OV")
for label in result.embeddings:
    print(label, len(result.network(label)))
result.export("runs/ov")
```

## Train and save

`fit(data, *, patient_epochs=100, graph_epochs=200, infer_epochs=3, seed=102, device="cpu")` returns a fitted `Result`. Use `device="cuda"` with a CUDA-enabled PyTorch installation. Each epoch count must be positive. `graph_epochs` caps the training stage, which can stop early. See [training](training.md) for stage definitions.

`model.config` contains the run settings. `model.history` contains per-epoch loss records. `model.save(path, threshold=0.5)` writes the checkpoint, settings, history and networks to a new directory.

## Score and export

```python
loaded = Result.load("runs/api")
edges = loaded.network("A", threshold=0)
print(edges.loc[~edges["prior"]].head())
loaded.export("runs/api_filtered", threshold=0.7)
```

Load only trusted checkpoints. Pass the training directory containing `model.pt`. The original subtype label selects the network. `network` returns a pandas DataFrame with `source`, `target`, `score` and `prior`. Both `network` and `export` default to a cutoff of 0.5. Cutoffs are inclusive and range from 0 to 1.

`export` writes the network CSVs, node mapping and summary to a fresh directory. Keep the training directory for future rescoring. Fit a new model for a different cohort.
