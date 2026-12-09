import re
import subprocess
import sys
import pytest
import anndata as ad
import mudata as mu
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

## VIASH START
meta = {
    "name": "spatial_autocorr",
    "resources_dir": "resources_test/",
    "config": "src/squidpy/spatial_autocorr/config.vsh.yaml",
    "executable": "target/docker/squidpy/spatial_autocorr/spatial_autocorr",
}
## VIASH END

input = f"{meta['resources_dir']}/xenium/xenium_tiny.qc.neighbors.h5mu"


@pytest.fixture
def filtered_input(random_h5mu_path):
    """rsc.gr.spatial_autocorr's default float32 reduction yields nan/inf
    on constant or low-variance genes, which the xenium test panel has
    several of. Drop genes detected in fewer than 3 cells before passing
    to the component - matches typical pre-spatial-autocorr filtering."""
    mu_in = mu.read_h5mu(input)
    rna = mu_in.mod["rna"]
    sc.pp.filter_genes(rna, min_cells=3)
    path = random_h5mu_path()
    mu_in.write(path)
    return path


CONSTANT_GENES = ["constant_zero", "constant_two"]


@pytest.fixture
def input_with_constant_genes(random_h5mu_path):
    """The test data with two constant genes added: one that is not detected
    in any cell and one with the same non-zero value in every cell."""
    rna = mu.read_h5mu(input).mod["rna"]
    n_obs = rna.n_obs
    X = sp.hstack(
        [
            rna.X,
            sp.csr_matrix((n_obs, 1), dtype=rna.X.dtype),
            sp.csr_matrix(np.full((n_obs, 1), 2.0, dtype=rna.X.dtype)),
        ],
        format="csr",
    )
    var = pd.DataFrame(index=pd.Index([*rna.var_names, *CONSTANT_GENES]))
    rna_with_constant = ad.AnnData(
        X=X,
        obs=rna.obs,
        var=var,
        obsp={"spatial_connectivities": rna.obsp["spatial_connectivities"]},
    )
    path = random_h5mu_path()
    mu.MuData({"rna": rna_with_constant}).write(path)
    return path


def test_run(run_component, random_h5mu_path, filtered_input):
    output = random_h5mu_path()
    cmd_pars = [
        "--input",
        filtered_input,
        "--output",
        output,
        "--output_compression",
        "gzip",
        "--mode",
        "moran",
        "--n_perms",
        "10",
    ]
    run_component(cmd_pars)

    assert output.is_file(), "No output was created."

    mu_output = mu.read_h5mu(output)
    assert "rna" in mu_output.mod, 'Output should contain data.mod["rna"].'
    rna_out = mu_output.mod["rna"]

    assert "moranI" in rna_out.uns, "moranI key missing from .uns."
    df = rna_out.uns["moranI"]
    assert isinstance(df, pd.DataFrame), "moranI should be a DataFrame."
    assert not df.empty, "moranI DataFrame is empty."
    assert "I" in df.columns, "Expected statistic column 'I' in moranI."
    # Moran's I lies in roughly [-1, 1].
    assert df["I"].max() <= 1.0, "Moran's I should not exceed 1."
    assert df["I"].min() >= -1.0, "Moran's I should not fall below -1."


def test_geary(run_component, random_h5mu_path, filtered_input):
    """Geary's C mode should write a `gearyC` DataFrame to .uns."""
    output = random_h5mu_path()
    run_component(
        [
            "--input",
            filtered_input,
            "--output",
            output,
            "--output_compression",
            "gzip",
            "--mode",
            "geary",
            "--n_perms",
            "10",
        ]
    )

    rna_out = mu.read_h5mu(output).mod["rna"]
    assert "gearyC" in rna_out.uns, "gearyC key missing from .uns."
    df = rna_out.uns["gearyC"]
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert "C" in df.columns, "Expected statistic column 'C' in gearyC."


def test_genes_subset(run_component, random_h5mu_path, filtered_input):
    """Passing --input_genes should restrict the analysis to that subset."""
    mu_input = mu.read_h5mu(filtered_input)
    genes = list(mu_input.mod["rna"].var_names[:5])

    output = random_h5mu_path()
    run_component(
        [
            "--input",
            filtered_input,
            "--output",
            output,
            "--output_compression",
            "gzip",
            "--mode",
            "moran",
            "--n_perms",
            "10",
            "--input_genes",
            ",".join(genes),
        ]
    )

    df = mu.read_h5mu(output).mod["rna"].uns["moranI"]
    assert len(df) == len(genes), (
        f"Expected results for {len(genes)} genes, got {len(df)}."
    )
    for g in genes:
        assert g in df.index, f"Gene {g} missing from output index."


def test_obsp_connectivities(run_component, random_h5mu_path, filtered_input):
    """A custom --obsp_connectivities should be picked up as the adjacency."""
    mu_orig = mu.read_h5mu(filtered_input)
    mu_orig.mod["rna"].obsp["custom_connectivities"] = (
        mu_orig.mod["rna"].obsp["spatial_connectivities"].copy()
    )
    del mu_orig.mod["rna"].obsp["spatial_connectivities"]
    input_custom = random_h5mu_path()
    mu_orig.write(input_custom)

    output = random_h5mu_path()
    run_component(
        [
            "--input",
            str(input_custom),
            "--output",
            output,
            "--output_compression",
            "gzip",
            "--mode",
            "moran",
            "--n_perms",
            "10",
            "--obsp_connectivities",
            "custom_connectivities",
        ]
    )

    rna_out = mu.read_h5mu(output).mod["rna"]
    assert "moranI" in rna_out.uns, (
        "Output should contain .uns['moranI'] when using a custom adjacency."
    )


def test_corr_method_disabled(run_component, random_h5mu_path, filtered_input):
    """Passing an empty --corr_method should leave p-values uncorrected.

    The exact column naming for corrected p-values depends on the
    rapids-singlecell version, so we only assert that the run succeeds and
    that no `*_fdr_bh` column is present in the output.
    """
    output = random_h5mu_path()
    run_component(
        [
            "--input",
            filtered_input,
            "--output",
            output,
            "--output_compression",
            "gzip",
            "--mode",
            "moran",
            "--n_perms",
            "10",
            "--corr_method",
            "",
        ]
    )

    df = mu.read_h5mu(output).mod["rna"].uns["moranI"]
    assert not any("fdr_bh" in c for c in df.columns), (
        "Disabling --corr_method should not produce FDR-corrected columns."
    )


@pytest.mark.parametrize(
    "mode, result_key, stat",
    [("moran", "moranI", "I"), ("geary", "gearyC", "C")],
)
def test_constant_genes(
    run_component, random_h5mu_path, input_with_constant_genes, mode, result_key, stat
):
    """Constant genes are left out of the computation and reported with NaN in
    every column, while the other genes get scores and corrected p-values."""
    output = random_h5mu_path()
    run_component(
        [
            "--input",
            input_with_constant_genes,
            "--output",
            output,
            "--output_compression",
            "gzip",
            "--mode",
            mode,
            "--n_perms",
            "10",
        ]
    )

    rna_out = mu.read_h5mu(output).mod["rna"]
    df = rna_out.uns[result_key]
    assert set(df.index) == set(rna_out.var_names), (
        "Every gene should have a row in the result."
    )
    assert df.loc[CONSTANT_GENES].isna().all().all(), (
        "Constant genes should have NaN in every column."
    )
    tested = df.drop(index=CONSTANT_GENES)
    assert tested[stat].notna().all(), (
        f"Non-constant genes should have a '{stat}' score."
    )
    corrected_columns = [c for c in df.columns if c.endswith("_fdr_bh")]
    assert corrected_columns, "Expected FDR-corrected p-value columns."
    assert tested[corrected_columns].notna().all().all(), (
        "Corrected p-values of the non-constant genes should not be NaN."
    )


def test_constant_genes_highly_variable(
    run_component, random_h5mu_path, input_with_constant_genes
):
    """Without --input_genes, only the highly variable genes are selected, and
    a constant gene among them is reported with NaN."""
    mu_in = mu.read_h5mu(input_with_constant_genes)
    rna = mu_in.mod["rna"]
    hvg = [rna.var_names[0], rna.var_names[1], "constant_zero"]
    rna.var["highly_variable"] = rna.var_names.isin(hvg)
    input_hvg = random_h5mu_path()
    mu_in.write(input_hvg)

    output = random_h5mu_path()
    run_component(
        [
            "--input",
            input_hvg,
            "--output",
            output,
            "--output_compression",
            "gzip",
            "--mode",
            "moran",
            "--n_perms",
            "10",
        ]
    )

    df = mu.read_h5mu(output).mod["rna"].uns["moranI"]
    assert set(df.index) == set(hvg), (
        f"Expected results for the highly variable genes {hvg}, got {list(df.index)}."
    )
    assert df.loc["constant_zero"].isna().all(), (
        "The constant highly variable gene should have NaN in every column."
    )


def test_use_all_genes(run_component, random_h5mu_path, input_with_constant_genes):
    """--use_all_genes selects all genes, even when highly variable genes are
    annotated."""
    mu_in = mu.read_h5mu(input_with_constant_genes)
    rna = mu_in.mod["rna"]
    rna.var["highly_variable"] = rna.var_names.isin(rna.var_names[:2])
    input_hvg = random_h5mu_path()
    mu_in.write(input_hvg)

    output = random_h5mu_path()
    run_component(
        [
            "--input",
            input_hvg,
            "--output",
            output,
            "--output_compression",
            "gzip",
            "--mode",
            "moran",
            "--n_perms",
            "10",
            "--use_all_genes",
            "true",
        ]
    )

    df = mu.read_h5mu(output).mod["rna"].uns["moranI"]
    assert set(df.index) == set(rna.var_names), (
        f"Expected results for all genes {list(rna.var_names)}, got {list(df.index)}."
    )
    assert df.loc[CONSTANT_GENES].isna().all().all(), (
        "Constant genes should have NaN in every column."
    )


def test_only_constant_genes(
    run_component, random_h5mu_path, input_with_constant_genes
):
    """Selecting only constant genes fails with a clear message."""
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_component(
            [
                "--input",
                input_with_constant_genes,
                "--output",
                random_h5mu_path(),
                "--input_genes",
                ",".join(CONSTANT_GENES),
            ]
        )
    assert re.search(
        r"All 2 selected genes have the same value in every cell",
        err.value.stdout.decode("utf-8"),
    )


def test_unknown_input_genes(run_component, random_h5mu_path, filtered_input):
    """Genes in --input_genes that are not in .var_names fail with a clear message."""
    with pytest.raises(subprocess.CalledProcessError) as err:
        run_component(
            [
                "--input",
                filtered_input,
                "--output",
                random_h5mu_path(),
                "--input_genes",
                "not_a_gene",
            ]
        )
    assert re.search(
        r"--input_genes contains genes that are not in \.var_names of modality "
        r"'rna': not_a_gene",
        err.value.stdout.decode("utf-8"),
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
