# Bundled datasets

Run `gesubnet datasets` to list the installed cohorts or `gesubnet validate --dataset OV` to see subtype counts. All four ZIP files are included in the package and can be read offline.

| Cohort | Samples | Participants | Subtypes | Measured / network genes | Prior pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| BRCA | 638 | 638 | 5 | 102 / 146 | 868 |
| GBM | 416 | 416 | 5 | 74 / 102 | 203 |
| LGG | 451 | 451 | 3 | 71 / 103 | 345 |
| OV | 291 | 288 | 4 | 55 / 109 | 159 |

## Expression and subtype labels

The expression data come from [The Cancer Genome Atlas (TCGA) Research Network](https://www.cancer.gov/about-nci/organization/dcb/research-programs/past-programs/tcga) through the [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/). Please acknowledge the TCGA Research Network when using these data.

Each `expression.csv` is the project's processed, sample-ordered matrix. The [paper and appendix](https://arxiv.org/abs/2410.13178) describe cross-platform feature filtering, RSEM-to-FPKM conversion for HiSeq, normalization, batch correction and log transformation. The loader reads the stored values directly. All four packaged matrices contain 11,327 features. The paper reports 11,273 for GBM, 11,124 for LGG and 11,324 for OV. Use the stored dimensions when writing code.

The numeric subtype codes in `labels.csv` follow the original ordered label files. They were paired with expression column IDs by position. Treat the codes as cohort-specific group identifiers. A verified crosswalk to clinical subtype names is unavailable.

Participant counts use the first 12 characters of each [TCGA barcode](https://docs.gdc.cancer.gov/Encyclopedia/pages/TCGA_Barcode/). OV includes 287 primary and four recurrent tumor samples according to the [sample type codes](https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/sample-type-codes). Three participants have both sample types. Two pairs have different subtype labels. Training retains each sample separately. Keep samples from the same participant together if creating evaluation splits.

## Network construction

The paper describes cancer panel selection using KEGG, STRING, InterPro and Monarch. The packaged `edges.csv` files use the project's full physical and functional [STRING](https://string-db.org/) interaction tables, converted to undirected gene pairs with named endpoints. Each `nodes.csv` records the mapping to measured features, including historical symbols such as PRKN to PARK2 in OV. A blank feature leaves a gene in the graph but excludes it from expression reconstruction. The exact STRING release was not recorded in these tables.

## Terms of use

The MIT license covers GeSubNet software. Source data retain their own terms. STRING publishes its downloads under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit STRING and describe any changes following its [reuse guidance](https://www.string-db.org/cgi/access?footer_active_subpage=licensing).

These archives contain sample barcodes. The [GDC access policy](https://gdc.cancer.gov/access-data/data-access-processes-and-tools) distinguishes open and controlled files. The original file-level GDC manifest is unavailable here, so access status and redistribution permissions for the exact inputs remain unverified. Confirm those permissions before public redistribution.
