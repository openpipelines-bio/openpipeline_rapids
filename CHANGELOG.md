# openpipeline_rapids 0.4.0

## NEW FEATURES

* `squidpy/spatial_autocorr`: added `--use_all_genes` to use all genes even when highly variable
  genes are annotated in `.var["highly_variable"]` (PR #120).

## BUG FIXES

* `squidpy/spatial_autocorr`: genes that have the same value in every cell no longer make the
  component fail. They are left out of the computation and of the multiple-testing correction,
  and reported with NaN in every column (PR #120).

# openpipeline_rapids v0.3.0

## NEW FEATURES

* All components retry once with RMM managed memory when the GPU runs out of memory, so inputs
  that do not fit in VRAM can still be processed by spilling to host RAM, at the cost of speed.
  The retry is logged as a warning. Pass `--managed_memory` to use managed memory from the start
  instead (PR #113).

## BUG FIXES

* `on_gpu` now moves the requested layer (or, with `convert_all`, every layer) back to the CPU
  after the block, not only `.X`. Before, those layers stayed on the GPU after the GPU step
  (PR #116).

# openpipeline_rapids v0.2.0

## BREAKING CHANGES

* Removed the CPU/GPU wrappers (`wrappers/*`) and the workflows `workflows/rna/log_normalize` and
  `workflows/multiomics/neighbors_leiden_umap`. This package no longer depends on other
  OpenPipelines packages and now only contains GPU components. The CPU/GPU switch (`--device_type`)
  moves to openpipeline (openpipelines-bio/openpipeline#1225), and the `squidpy/spatial_autocorr`
  wrapper moves to openpipeline_spatial (openpipelines-bio/openpipeline_spatial#108) (PR #110).

* Bumped RAPIDS (`cudf-cu13`, `cuml-cu13`, `cugraph-cu13`, `cuvs-cu13`) from 26.04 to 26.10, which
  moves the images to pandas 3 and anndata 0.13 (PR #107). String indexes and columns are now
  written as `nullable-string-array`. Components on pandas 2 / anndata 0.12, such as openpipeline
  up to and including v4.2.0, can read these files but fail to write them back. Combine these
  components only with openpipeline releases that are on pandas 3.

* Bumped `mudata` from 0.3.2 to 0.4.1. Modality `.obs`/`.var` columns are no longer synced to the
  global `.obs`/`.var`. The components only update the modality they process. This also resolves
  the build-time `scverse-misc` version conflict with rapids-singlecell (PR #111).

## MINOR CHANGES

* Bumped `rapids-singlecell-cu13` from 0.15.0 to 0.18.1 (PR #103). Upstream changes that are
  visible in component output:
  * `preprocessing/filter_cells` and `preprocessing/filter_genes` only annotate the count column
    that matches the threshold used (`n_counts` for `--min_counts`/`--max_counts`, `n_genes` or
    `n_cells` otherwise), instead of both.
  * `preprocessing/harmony_integrate` now computes in float32, uses a k-means++ initialization
    and models multiple `--obs_covariates` separately, so seeded results differ from earlier
    versions.
  * `tools/umap` runs the correct number of epochs for inputs above 10,000 cells, which changes
    embeddings for large datasets.
  * `preprocessing/bbknn` connectivities now match the upstream bbknn package.
  * `squidpy/spatial_autocorr` normalizes Geary's C p-values like squidpy 1.8.2.

* `preprocessing/highly_variable_genes`: missing values in the boolean `highly_variable` and
  `highly_variable_intersection` columns are filled with `False` (PR #105).

## BUG FIXES

* `preprocessing/pca`: a `--var_input` column containing NA values is now rejected with a clear
  error. Previously `pd.NA` crashed the boolean cast and `NaN` was silently read as `True`,
  pulling those genes into the PCA (PR #105).

# openpipeline_rapids v0.1.3

## BUG FIXES

* Replaced non-ASCII characters in configs and scripts with ASCII equivalents (PR #101).

# openpipeline_rapids v0.1.2

## BUG FIXES

* Passing an explicit empty string for `--layer`/`--input_layer` (a sentinel for "use .X")
  no longer crashes GPU preprocessing components with `KeyError: ''`; it is now normalized
  to `None` like an omitted argument (PR #100).

# openpipeline_rapids v0.1.1

## BUG FIXES

* `preprocessing/highly_variable_genes`: the boolean `highly_variable` column is now also
  included in the `.varm` output instead of being dropped while moving the per-gene HVG
  metrics out of `.var` (PR #98).

# openpipeline_rapids v0.1.0

## NEW FEATURES

Initial release of **OpenPipeline Rapids**: GPU-accelerated single-cell components built on
[rapids-singlecell](https://rapids-singlecell.readthedocs.io/), targeting x86_64 + CUDA 13.
Components wrap their rapids-singlecell equivalents and mirror the interfaces of their CPU
counterparts in [openpipeline](https://github.com/openpipelines-bio/openpipeline) so they can be
swapped in 1:1.

* Preprocessing components: `preprocessing/normalize_total`, `preprocessing/log1p`,
  `preprocessing/scale`, `preprocessing/regress_out`, `preprocessing/pca`,
  `preprocessing/neighbors`, `preprocessing/highly_variable_genes`,
  `preprocessing/calculate_qc_metrics`, `preprocessing/filter_cells`,
  `preprocessing/filter_genes`, `preprocessing/scrublet`, `preprocessing/harmony_integrate`,
  `preprocessing/bbknn`.

* Tools components: `tools/umap`, `tools/tsne`, `tools/leiden`.

* Squidpy components: `squidpy/spatial_autocorr`.

* Workflows: `workflows/rna/log_normalize` and `workflows/multiomics/neighbors_leiden_umap`,
  plus CPU/GPU wrapper workflows under `wrappers/` that switch between the in-repo GPU
  components and their upstream openpipeline CPU equivalents.
