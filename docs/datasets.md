# Bundled datasets

Run `gesubnet datasets` to list the installed cohorts or `gesubnet validate --dataset OV` to see subtype counts. All four ZIP files are included in the package and can be read offline.

| Cohort | Samples | Participants | Subtypes | Measured / network genes | Prior pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| BRCA | 638 | 638 | 5 | 101 / 143 | 868 |
| GBM | 416 | 416 | 5 | 57 / 72 | 203 |
| LGG | 451 | 451 | 3 | 65 / 88 | 345 |
| OV | 291 | 288 | 4 | 34 / 66 | 159 |

## Expression and subtype labels

The expression data come from [The Cancer Genome Atlas (TCGA) Research Network](https://www.cancer.gov/about-nci/organization/dcb/research-programs/past-programs/tcga) through the [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/). Please acknowledge the TCGA Research Network when using these data.

Each `expression.csv` is the project's processed, sample-ordered matrix. The [paper and appendix](https://arxiv.org/abs/2410.13178) describe cross-platform feature filtering, RSEM-to-FPKM conversion for HiSeq, normalization, batch correction and log transformation. The loader reads the stored values directly. All four packaged matrices contain 11,327 features. The paper reports 11,273 for GBM, 11,124 for LGG and 11,324 for OV. Read the input dimensions from `data.expression.shape`.

The numeric subtype codes in `labels.csv` follow the original ordered label files. They were paired with expression column IDs by position. Use each code within its cohort. For example, group 0 in LGG and group 0 in BRCA refer to separate groups.

Participant counts use the first 12 characters of each [TCGA barcode](https://docs.gdc.cancer.gov/Encyclopedia/pages/TCGA_Barcode/). OV includes 287 primary and four recurrent tumor samples according to the [sample type codes](https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/sample-type-codes). Three participants have both sample types. Two pairs have different subtype labels. Training retains each sample separately. Keep samples from the same participant together if creating evaluation splits.

## Network construction

The paper describes cancer panel selection using KEGG, STRING, InterPro and Monarch. Following Appendix B.4, the loader removes isolated nodes before training and preserves the order of the remaining genes. The packaged `edges.csv` files use the project's full physical and functional [STRING](https://string-db.org/) interaction tables, converted to undirected gene pairs with named endpoints. Each `nodes.csv` records the mapping to measured features, including historical symbols such as PRKN to PARK2 in OV. A blank feature leaves a gene in the graph but excludes it from expression reconstruction. For reproducible comparisons, use the interaction tables bundled with this version.

## Terms of use

The MIT license covers GeSubNet software. Source data retain their own terms. STRING publishes its downloads under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit STRING and describe any changes following its [reuse guidance](https://www.string-db.org/cgi/access?footer_active_subpage=licensing).

The archives include TCGA sample barcodes. Before redistributing data, check the [GDC access policy](https://gdc.cancer.gov/access-data/data-access-processes-and-tools) against the original GDC file records. The package contains processed matrices without the source file manifest.
