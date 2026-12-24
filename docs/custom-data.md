# Train on your own data

After [installation](../README.md#installation), copy the [example files](../examples/cohort/) or create a directory named `my_cohort/`. Save the three CSV files below in it using UTF-8 encoding and the headers shown. The small synthetic example illustrates the input format and can be run directly. Replace the values with your cohort for analysis.

## 1. Prepare the expression matrix

**`expression.csv`** has one row per feature and one column per sample. Use unique feature and sample IDs. Supply normalized expression values on a comparable scale, with no missing or infinite values. Include at least two distinct sample profiles.

```csv
gene,S01,S02,S03,S04,S05,S06
G1,1.2,0.8,1.0,-1.1,-0.9,-1.0
G2,0.6,0.9,0.3,-0.5,-0.6,-0.7
G3,-0.8,-1.1,-0.5,0.9,0.6,0.9
G4,0.1,-0.4,0.3,0.5,-0.2,-0.3
```

## 2. Assign each sample to a subtype

**`labels.csv`** must contain exactly one subtype for every expression column. GeSubNet aligns samples by ID, so row order can differ from the expression matrix. IDs are case-sensitive.

```csv
sample,subtype
S01,A
S02,A
S03,A
S04,B
S05,B
S06,B
```

## 3. Supply the prior network

**`edges.csv`** lists undirected gene pairs. Include at least one edge and leave at least one possible pair absent for negative sampling. GeSubNet merges duplicate pairs and rejects self-loops.

```csv
source,target
G1,G2
G2,G3
```

By default, the genes in `edges.csv` define the network panel and must match expression IDs exactly. Here, GeSubNet can score G1–G3 even though that pair is absent from the prior. G4 contributes to patient encoding only.

## 4. Map gene IDs if needed

**`nodes.csv` is optional.** Skip it for the three-file example. Supply it when the network and expression IDs differ, when a gene lacks expression data, or when you want to include isolated nodes.

List every network gene once, including all edge endpoints. Each nonempty `feature` must match a unique expression row. The following example adds G4 to the panel and includes an unmeasured gene G5.

```csv
gene,feature
G1,G1
G2,G2
G3,G3
G4,G4
G5,
```

A blank feature gives the node zero expression input and excludes it from the reconstruction loss. At least one mapped gene must have nonzero expression. For large expression matrices, select a focused network panel. Dense graph operations and pair scoring scale quadratically with the number of network genes.

## 5. Train and export

```bash
gesubnet validate --data-dir my_cohort
gesubnet train --data-dir my_cohort --output runs/my_cohort --threshold 0
```

This exports all pairs for subtypes A and B. With the three required files alone, each network contains three pairs. Omit `--threshold 0` to export only scores of 0.5 or higher.

Validation checks file structure, ID alignment, finite numeric values and node mappings before training. Remove surrounding spaces from IDs and subtype labels. Warnings flag single-sample groups, panels with less than 50% of genes measured and graphs larger than 2,000 nodes. These are advisory thresholds.

## Inspect a candidate interaction

Open `runs/my_cohort/summary.json` and use the file listed for subtype A. In the three-file example the G1–G3 row has `prior=False`. A score from this synthetic dataset only demonstrates the output format.

See [the Python API](../README.md#python-api) to select pairs programmatically and [the training reference](training.md) for all options.
