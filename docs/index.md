---
title: Memory-efficient normalization and PCA of sparse count data
description: >-
  Analyze sparse count matrices in Python with implicit normalization,
  PCA, and correspondence analysis. Work directly with matrices or AnnData.
---

# Memory-efficient normalization and PCA of sparse count data

`sparse-count-pca` is a Python package for PCA and correspondence analysis
of sparse count matrices. It computes PCA of Pearson residuals, deviance
residuals, and other count transforms without storing the full dense matrix.
For single-cell and spatial transcriptomics workflows, it writes
Scanpy-compatible results to AnnData.

Many normalization methods turn zero counts into nonzero values, making a
sparse matrix dense. `sparse-count-pca` represents supported transforms exactly
as a [sparse matrix plus a low-rank term](concepts/sparse-plus-low-rank.md).
PCA operates directly on this representation.

## Minimal example

This example runs Pearson residual PCA on raw counts stored in
`adata.layers["counts"]`.

```python
import sparse_count_pca as scp

scp.residual_pca(
    adata,
    layer="counts",
    n_comps=50,
    model="poisson",
    residual="pearson",
)
```

Scores are written to `adata.obsm["X_pca"]`, component vectors to
`adata.varm["PCs"]`, and variance statistics and parameters to
`adata.uns["pca"]`. The raw counts are preserved.

By default, `residual_pca` uses a Poisson model and
[clips residuals](concepts/clipping-and-precision.md) at `±sqrt(n_obs / 30)`.
Scanpy's Pearson residual PCA defaults to a negative binomial model with
`theta=100` and clips at `±sqrt(n_obs)`.

[Install and run a complete example](getting-started.md)

## Choose your path

- **I already use Scanpy preprocessing.** See
  [coming from Scanpy](reference/compatibility.md#coming-from-scanpy) for what
  each call maps to and where the models differ.
- **I have a count matrix outside AnnData.** Use the
  [matrix API](reference/api/matrix.md) for PCA or correspondence analysis.
- **I want to compare the transforms.** The [transform catalog](transforms.md)
  records each one's formula, provenance, validation status, and exact
  interface names, and notes the distinctions that affect interpretation. It
  describes the options rather than recommending one.
- **I know which analysis I want.** Guides cover
  [residual PCA](guides/residual-pca.md),
  [normalized log1p](guides/log1p-normalization.md),
  [shifted CLR](guides/shifted-clr.md), and
  [correspondence analysis](guides/correspondence-analysis.md);
  [AnnData workflows](guides/anndata-workflows.md) covers count sources,
  variable selection, and output keys.
- **I want to plot normalized values or select highly variable genes.**
  Learn how to [inspect individual genes](guides/transform-reuse.md#plot-normalized-gene-values)
  or [rank genes by variance](guides/transform-reuse.md#rank-genes-by-variance)
  without storing the full normalized matrix.

## Citing sparse-count-pca

If you use `sparse-count-pca` in published work, please cite the version you
used. Each GitHub release is archived on Zenodo with its own DOI. The DOI
[10.5281/zenodo.23958796](https://doi.org/10.5281/zenodo.23958796)
always resolves to the latest release, and its Zenodo page lists the DOI of
each version. The repository's
[`CITATION.cff`](https://github.com/jgarthur/sparse_count_pca/blob/main/CITATION.cff)
holds the citation metadata, which the **Cite this repository** button on
[GitHub](https://github.com/jgarthur/sparse_count_pca) formats as APA or
BibTeX. Please also cite the methods behind the transforms you use; the
[transform catalog](transforms.md) lists each one's origin.

## For contributors and reviewers

The [architecture guide](development/architecture.md) explains the
implementation, the [package specification](development/specification.md)
defines expected behavior, and the [testing guide](development/testing.md)
describes the oracle and parity strategy.
