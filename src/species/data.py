import sys
from pathlib import Path

import numpy as np
import polars as pl

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

import data as shared_data
from data import AEF_SUMMARY_COLUMNS, BANDS, _complete_aef_patch, _write_dataset_csv
from species.constants import (
    COMPOSITE_MEAN_PATH,
    COMPOSITE_RAW_PATH,
    FOCUSED_MEAN_PATH,
    FOCUSED_RAW_PATH,
)


def prepare_datasets():
    """Prepare species datasets using the shared ICP and AEF datasets."""
    shared_paths = shared_data.DATASET_PATHS
    if not all(path.is_file() for path in shared_paths.values()):
        shared_paths = shared_data.prepare_datasets()

    composite_mean_path = prepare_comp_mean_dataset(shared_paths["icp"], shared_paths["aef_mean"])
    composite_raw_path = prepare_comp_raw_dataset(shared_paths["icp"], shared_paths["aef_raw"])
    focused_mean_path = prepare_focused_mean_species(composite_mean_path)
    focused_raw_path = prepare_focused_raw_species(composite_raw_path)

    return {
        **shared_paths,
        "composite_raw": composite_raw_path,
        "composite_mean": composite_mean_path,
        "focus_raw": focused_raw_path,
        "focus_mean": focused_mean_path,
    }


def prepare_comp_mean_dataset(
    icp_data_path: Path = shared_data.DATASET_PATHS["icp"],
    aef_data_path: Path = shared_data.DATASET_PATHS["aef_mean"],
    out_path: Path = COMPOSITE_MEAN_PATH,
    force=False,
) -> Path:
    """
    Join observed taxon proportions with AEF pixel means, medians, and population
    standard deviations per plot-year.
    `force = True` recreates all, even if the output file already exists.
    """
    return _prepare_composite(
        icp_data_path, aef_data_path, out_path, raw=False, force=force
    )


def prepare_comp_raw_dataset(
    icp_data_path: Path = shared_data.DATASET_PATHS["icp"],
    aef_data_path: Path = shared_data.DATASET_PATHS["aef_raw"],
    out_path: Path = COMPOSITE_RAW_PATH,
    force=False,
) -> Path:
    """
    Prepare composite data with one row per plot-year, taxon, and AEF pixel.
    Taxon proportions describe the plot-year and are repeated for each pixel.
    `force = True` recreates all, even if the output file already exists.
    """
    return _prepare_composite(
        icp_data_path, aef_data_path, out_path, raw=True, force=force
    )


def _prepare_composite(icp_data_path, aef_data_path, out_path, *, raw, force) -> Path:
    if not force and out_path.exists():
        return out_path

    keys = ["plot_id", "year"]
    tree_keys = [*keys, "tree_id"]

    trees = (
        pl.read_csv(
            icp_data_path,
            columns=[*tree_keys, "code_tree_species"],
            schema_overrides={
                "plot_id": pl.String,
                "year": pl.Int64,
                "tree_id": pl.String,
                "code_tree_species": pl.Int64,
            },
        )
        .drop_nulls()
        .unique()
    )
    if trees.select(pl.struct(tree_keys).n_unique()).item() != trees.height:
        raise ValueError("Conflicting taxon codes for the same tree and year.")

    composition = (
        trees.group_by(*keys, "code_tree_species")
        .len(name="n_trees")
        .with_columns(proportion=pl.col("n_trees") / pl.col("n_trees").sum().over(keys))
        .drop("n_trees")
        .rename({"code_tree_species": "tree_specie"})
    )

    coordinates = ["longitude", "latitude"]
    pixel_columns = ["pixel_id"] if raw else []
    embedding_columns = BANDS if raw else AEF_SUMMARY_COLUMNS
    aef = pl.read_csv(
        aef_data_path,
        columns=[*keys, *coordinates, *pixel_columns, *embedding_columns],
        schema_overrides={
            "plot_id": pl.String,
            "year": pl.Int64,
            **dict.fromkeys(pixel_columns, pl.Int64),
            **dict.fromkeys([*coordinates, *embedding_columns], pl.Float64),
        },
    ).drop_nulls(keys)
    if raw:
        complete = (
            aef.group_by(keys)
            .agg(complete=_complete_aef_patch(coordinates))
            .filter(pl.col("complete"))
            .select(keys)
        )
        aef = aef.join(complete, on=keys, how="semi")
    else:
        aef = aef.filter(
            pl.all_horizontal(pl.col([*coordinates, *embedding_columns]).is_finite())
        )

    dataset = (
        composition.join(aef, on=keys, how="inner", validate="m:m" if raw else "m:1")
        .select(
            "plot_id",
            "longitude",
            "latitude",
            "tree_specie",
            "year",
            "proportion",
            *pixel_columns,
            *embedding_columns,
        )
        .sort([*keys, *pixel_columns, "tree_specie"])
    )
    if dataset.is_empty():
        raise ValueError("No ICP plot-years match valid AlphaEarth embeddings.")

    _write_dataset_csv(dataset, out_path)
    n_matched = dataset.select(pl.struct(keys).n_unique()).item()
    n_icp = composition.select(pl.struct(keys).n_unique()).item()
    print(
        f"Saved {dataset.height:,} rows for {n_matched:,} of {n_icp:,} ICP plot-years."
    )
    return out_path


def prepare_focused_mean_species(
    composite_data_path: Path = COMPOSITE_MEAN_PATH,
    out_path: Path = FOCUSED_MEAN_PATH,
    force=False,
) -> Path:
    """
    Write focused taxon proportions with the coordinates and AEF pixel summaries from the composite.
    Codes 20, 118, and 134 represent beech, Norway spruce, and Scots pine.
    Code 98 pools oak codes 48, 51, and 98. Code -1 represents all other taxa.
    Keep all plot-years after grouping, including those dominated by Other.
    Set force to regenerate the CSV.
    """
    return _prepare_focused_species(
        composite_data_path, out_path, raw=False, force=force
    )


def prepare_focused_raw_species(
    composite_data_path: Path = COMPOSITE_RAW_PATH,
    out_path: Path = FOCUSED_RAW_PATH,
    force=False,
) -> Path:
    """
    Prepare focused taxon proportions with one row per plot-year, class, and AEF pixel.
    Use the same grouping as prepare_focused_mean_species for all plot-years.
    `force = True` recreates all, even if the output file already exists.
    """
    return _prepare_focused_species(
        composite_data_path, out_path, raw=True, force=force
    )


def _prepare_focused_species(composite_data_path, out_path, *, raw, force) -> Path:
    if not force and out_path.exists():
        return out_path

    keys = ["plot_id", "year"]
    coordinates = ["longitude", "latitude"]
    composite = pl.read_csv(
        composite_data_path,
        schema_overrides={
            "plot_id": pl.String,
            "year": pl.Int64,
            "tree_specie": pl.Int64,
        },
    )
    taxon = pl.col("tree_specie")
    # Count each observed taxon proportion once, even when repeated across pixels.
    taxon_keys = [*keys, "tree_specie"]
    taxon_proportions = (
        composite.select(*taxon_keys, "proportion").unique().sort(taxon_keys)
    )
    n_taxon_records = taxon_proportions.select(pl.struct(taxon_keys).n_unique()).item()
    if n_taxon_records != taxon_proportions.height:
        raise ValueError("Conflicting taxon proportions for the same plot-year.")
    composition = (
        taxon_proportions.with_columns(
            pl.when(taxon.is_in([48, 51, 98]))
            .then(98)
            .when(taxon.is_in([20, 118, 134]))
            .then(taxon)
            .otherwise(-1)
            .alias("tree_specie")
        )
        .group_by(*keys, "tree_specie", maintain_order=True)
        .agg(pl.col("proportion").sum())
    )

    pixel_columns = ["pixel_id"] if raw else []
    embedding_columns = BANDS if raw else AEF_SUMMARY_COLUMNS
    embeddings = composite.select(
        *keys, *coordinates, *pixel_columns, *embedding_columns
    ).unique()
    if raw:
        n_pixels = embeddings.select(pl.struct(*keys, "pixel_id").n_unique()).item()
        if n_pixels != embeddings.height:
            raise ValueError(
                "Conflicting AEF features for the same plot-year and pixel."
            )
    dataset = (
        composition.join(embeddings, on=keys, validate="m:m" if raw else "m:1")
        .select(
            "plot_id",
            *coordinates,
            "tree_specie",
            "year",
            "proportion",
            *pixel_columns,
            *embedding_columns,
        )
        .sort([*keys, *pixel_columns, "tree_specie"])
    )
    if dataset.is_empty():
        raise ValueError(
            "No plot-years have grouped taxon proportions and AEF embeddings."
        )

    _write_dataset_csv(dataset, out_path)
    n_plot_years = dataset.select(pl.struct(keys).n_unique()).item()
    print(
        f"Saved {n_plot_years:,} plot-years across {dataset['plot_id'].n_unique():,} plots to {out_path}."
    )
    return out_path


def load_aef_pixel_patches(aef_data_path: Path, plot_years: pl.DataFrame) -> np.ndarray:
    """Load one row-major 5 x 5 AEF patch per requested plot-year, in input order."""
    keys = ["plot_id", "year"]
    requests = plot_years.select(keys).with_row_index("patch_index")
    pixels = (
        pl.scan_csv(aef_data_path, schema_overrides={"plot_id": pl.String})
        .select(*keys, "pixel_id", *BANDS)
        .unique()
        .join(requests.lazy(), on=keys, validate="m:1")
        .sort(["patch_index", "pixel_id"])
        .collect()
    )
    if not (
        np.array_equal(
            pixels["patch_index"].to_numpy(), np.repeat(np.arange(requests.height), 25)
        )
        and np.array_equal(
            pixels["pixel_id"].to_numpy(), np.tile(np.arange(25), requests.height)
        )
    ):
        raise ValueError(
            "Expected exactly one of each pixel ID (0 to 24) per plot-year."
        )

    values = pixels.select(BANDS).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Expected finite AEF embeddings for every requested pixel.")
    return values.reshape(requests.height, 5, 5, len(BANDS))


def get_top_n_species(df: pl.DataFrame | pl.LazyFrame, n: int = 20) -> list[int]:
    """Return ICP taxon codes ranked by the number of plots where they occur."""

    ranked = (
        df.lazy()
        .filter(pl.col("proportion") > 0)
        .select("plot_id", pl.col("tree_specie").cast(pl.Int64))
        .drop_nulls()
        .unique()
        .group_by("tree_specie")
        .len(name="n_plots")
        .sort(["n_plots", "tree_specie"], descending=[True, False])
        .head(n)
        .select("tree_specie")
        .collect()
    )
    return ranked["tree_specie"].to_list()


if __name__ == "__main__":
    prepare_datasets()
