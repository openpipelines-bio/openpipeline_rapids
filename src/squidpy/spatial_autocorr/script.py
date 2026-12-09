import sys
import numpy as np
import pandas as pd
import rapids_singlecell as rsc
from scipy.sparse import issparse

## VIASH START
par = {
    "input": "resources_test/xenium/xenium_tiny.qc.neighbors.h5mu",
    "output": "output.h5mu",
    "modality": "rna",
    "layer": None,
    "obsp_connectivities": "spatial_connectivities",
    "input_genes": None,
    "use_all_genes": False,
    "mode": "moran",
    "n_perms": None,
    "transformation": True,
    "two_tailed": False,
    "corr_method": "fdr_bh",
    "use_sparse": True,
    "output_compression": None,
    "managed_memory": False,
}
meta = {"name": "spatial_autocorr"}
## VIASH END

sys.path.append(meta["resources_dir"])
from setup_logger import setup_logger
from anndata_io import read_modality, write_modality
from gpu import run_with_managed_memory_fallback

logger = setup_logger()

dat = read_modality(par["input"], par["modality"], logger)

logger.info(par)

if par["obsp_connectivities"] not in dat.obsp.keys():
    raise ValueError(
        f"Could not find .obsp key '{par['obsp_connectivities']}' in modality "
        f"'{par['modality']}'. Run a spatial neighbors component first."
    )

if par["layer"] and par["layer"] not in dat.layers.keys():
    raise ValueError(
        f"Layer '{par['layer']}' not found in modality '{par['modality']}'."
    )

genes = par["input_genes"]
if genes is not None and len(genes) == 0:
    genes = None

# Without --input_genes, select the genes the way rsc.gr.spatial_autocorr does:
# the highly variable genes if they are annotated, otherwise all genes.
# --use_all_genes selects all genes even when highly variable genes are annotated.
if genes is None:
    if "highly_variable" in dat.var and not par["use_all_genes"]:
        genes = dat.var_names[dat.var["highly_variable"].to_numpy()].tolist()
    else:
        genes = dat.var_names.tolist()

missing_genes = [gene for gene in genes if gene not in dat.var_names]
if missing_genes:
    raise ValueError(
        f"--input_genes contains genes that are not in .var_names of modality "
        f"'{par['modality']}': {', '.join(missing_genes)}."
    )


def column_values(reduction):
    """Flatten the result of a column-wise reduction of a sparse or dense matrix."""
    if issparse(reduction):
        reduction = reduction.toarray()
    return np.asarray(reduction).ravel()


def find_constant_genes(dat, genes, layer):
    """Return the genes in `genes` that have the same value in every cell.

    Moran's I and Geary's C divide by the sum of squared deviations of a gene
    from its mean, which is zero for these genes. rsc.gr.spatial_autocorr
    raises on the resulting nan scores.
    """
    matrix = dat.layers[layer] if layer else dat.X
    gene_idx = dat.var_names.get_indexer(genes)
    col_max = column_values(matrix.max(axis=0))[gene_idx]
    col_min = column_values(matrix.min(axis=0))[gene_idx]
    return [gene for gene, constant in zip(genes, col_max == col_min) if constant]


constant_genes = find_constant_genes(dat, genes, par["layer"])
if len(constant_genes) == len(genes):
    raise ValueError(
        f"All {len(genes)} selected genes have the same value in every cell, so "
        "their spatial autocorrelation is undefined."
    )
if constant_genes:
    logger.warning(
        "%d of the %d selected genes have the same value in every cell. Their "
        "spatial autocorrelation is undefined, so they are left out of the "
        "computation and reported with NaN in every column.",
        len(constant_genes),
        len(genes),
    )
constant_set = set(constant_genes)
tested_genes = [gene for gene in genes if gene not in constant_set]

# An empty --corr_method disables multiple-testing correction.
corr_method = par["corr_method"] or None


def compute_autocorr():
    logger.info("Computing spatial autocorrelation (%s).", par["mode"])
    rsc.gr.spatial_autocorr(
        dat,
        connectivity_key=par["obsp_connectivities"],
        genes=tested_genes,
        mode=par["mode"],
        transformation=par["transformation"],
        n_perms=par["n_perms"],
        two_tailed=par["two_tailed"],
        corr_method=corr_method,
        layer=par["layer"],
        use_sparse=par["use_sparse"],
    )


run_with_managed_memory_fallback(
    compute_autocorr, logger, managed_memory=par["managed_memory"]
)

result_key = "moranI" if par["mode"] == "moran" else "gearyC"
if result_key in dat.uns:
    df = dat.uns[result_key]
    if constant_genes:
        # Give each constant gene a row of NaN, so the result covers every
        # selected gene.
        constant_index = pd.Index(constant_genes, dtype=df.index.dtype)
        df = df.reindex(df.index.append(constant_index))
        dat.uns[result_key] = df
    if not df.empty:
        stat_col = "I" if par["mode"] == "moran" else "C"
        logger.info("Top spatially variable features:")
        logger.info(df.sort_values(by=stat_col, ascending=False).head().to_string())
else:
    logger.warning("Expected key '%s' not found in .uns after computation.", result_key)

write_modality(
    dat, par["output"], par["input"], par["modality"], par["output_compression"], logger
)
