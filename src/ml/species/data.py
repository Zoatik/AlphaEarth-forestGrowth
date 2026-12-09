import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent.parent

sys.path.insert(0, str(SRC_DIR))

import ee
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from tqdm.auto import tqdm

from collections import defaultdict
from math import floor
from tempfile import NamedTemporaryFile

from pyproj import Transformer

from ml.species.constants import *
from utils import dms_to_decimal


def prepare_datasets():
    """
    Prepare the datasets needed for species related analysis. <br>
    Returns the dataset paths for ICP and the raw and mean AEF, composite, and focused datasets.
    """
    # Prepare icp related datset
    icp_path = prepare_icp_dataset()

    # Prepare aef related dataset
    aef_raw_path = prepare_aef_raw_dataset(icp_path)
    aef_mean_path = prepare_aef_mean_dataset(aef_raw_path)

    # Prepare composite dataset (aef + icp)
    composite_mean_path = prepare_comp_mean_dataset(icp_path, aef_mean_path)
    composite_raw_path = prepare_comp_raw_dataset(icp_path, aef_raw_path)

    # Prepare focused species composite dataset
    focused_mean_path = prepare_focused_mean_species(composite_mean_path)
    focused_raw_path = prepare_focused_raw_species(composite_raw_path)

    return {
        "icp": icp_path,
        "aef_raw": aef_raw_path,
        "aef_mean": aef_mean_path,
        "composite_raw": composite_raw_path,
        "composite_mean": composite_mean_path,
        "focus_raw": focused_raw_path,
        "focus_mean": focused_mean_path,
    }


def prepare_icp_dataset(
    out_path: Path = ICP_AXEL_DIR / "icp_species_2017_2024.csv", force=False
) -> Path:
    """
    Prepare species related dataset. <br>
    The output dataset columns are : `tree_id` | `plot_id` | `longitude` | `latitude` | `code_tree_species` | `year` <br>
    `force = True` recreates all, even if the output file already exists.
    """
    if not force and out_path.exists():
        return out_path

    # retrieve trees and plot infos from cc and gr ICP datasets
    print("## Retrieving cc and gr data...")
    cc_df, gr_df = _prepare_cc_gr()

    # combine cc_df and gr_df observations with si_tco
    # clean the merged dataset to avoid conflicts (duplicate)
    print("## Combining cc and gr data...")
    trees = _combine_cc_gr(cc_df, gr_df)
    cleaned_trees = _clean_conflicts(trees)

    # retrieve non-precise coord. with gdp dataset
    print("## Retrieving rounded coordinates...")
    species_df = _retrieve_coords(cleaned_trees)

    # Retrieve precise coordinates from si_plt_precise_coords.csv
    print("## Retrieving precise coordinates...")
    species_df = _retrieve_precised_coords(species_df)

    species_df.write_csv(out_path)

    print(f"Species dataset saved to {out_path}.")

    return out_path


def prepare_aef_raw_dataset(
    icp_data_path: Path = ICP_AXEL_DIR / "icp_species_2017_2024.csv",
    out_path: Path = AEF_DIR / "aef_raw_2017_2024.csv",
    force=False,
) -> Path:
    """
    Prepare AEF dataset with 50m x 50m squares (raw) around precise coordinates from `icp_data_path`. <br>
    The output dataset columns are : `plot_id` | `year` | `longitude` | `latitude` | `pixel_id` |`A0, A1, ..., A63` <br>
    `force = True` recreates all, even if the output file already exists.
    """
    if not force and out_path.exists():
        return out_path

    keys = ["plot_id", "year"]
    requests = (
        pl.read_csv(
            icp_data_path,
            columns=[*keys, "precise_lon", "precise_lat"],
            schema_overrides={
                "plot_id": pl.String,
                "year": pl.Int64,
                "precise_lon": pl.Float64,
                "precise_lat": pl.Float64,
            },
        )
        .rename({"precise_lon": "longitude", "precise_lat": "latitude"})
        .select(*keys, "longitude", "latitude")
        .drop_nulls()
        .filter(
            pl.col("longitude").is_between(-180, 180),
            pl.col("latitude").is_between(-90, 90),
        )
        .unique()
        .sort(keys)
    )

    if requests.is_empty():
        raise ValueError("No plot-years have valid precise coordinates.")
    if requests.select(pl.struct(keys).n_unique()).item() != requests.height:
        raise ValueError("Conflicting coordinates for the same plot-year.")

    if not ee.data.is_initialized():
        ee.Authenticate(auth_mode="localhost")
        ee.Initialize(project="forest-growth-icp-aef")

    batches = defaultdict(list)
    transformers = {}

    for plot_id, year, lon, lat in tqdm(
        requests.iter_rows(),
        total=requests.height,
        desc="Preparing patches",
        unit="patch",
    ):
        zone = min(int((lon + 180) // 6) + 1, 60)
        epsg = (32600 if lat >= 0 else 32700) + zone
        crs = f"EPSG:{epsg}"

        if crs not in transformers:
            transformers[crs] = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

        x, y = transformers[crs].transform(lon, lat)
        x, y = 10 * floor(x / 10), 10 * floor(y / 10)
        patch = ee.Geometry.Rectangle(
            [x - 20, y - 20, x + 30, y + 30],
            proj=crs,
            geodesic=False,
        )
        batches[year, crs].append(ee.Feature(patch, {"plot_id": plot_id, "year": year}))

    aef = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").select(BANDS)
    reducer = ee.Reducer.toList(len(BANDS) + 2).setOutputs(["pixels"])
    rows = []

    batch_size = 50
    total_batches = sum(
        (len(features) + batch_size - 1) // batch_size for features in batches.values()
    )

    with tqdm(
        total=total_batches, desc="Fetching AlphaEarth", unit="batch"
    ) as progress:
        for (year, crs), features in sorted(batches.items()):
            annual = aef.filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            pixel_coordinates = ee.Image.pixelCoordinates(
                ee.Projection(crs, GRID_TRANSFORM)
            )
            progress.set_postfix_str(f"{year} · {crs}")

            for start in range(0, len(features), batch_size):
                patches = ee.FeatureCollection(features[start : start + batch_size])
                image = (
                    annual.filterBounds(patches.geometry(maxError=1))
                    .mosaic()
                    .select(BANDS)
                )
                valid = image.mask().reduce(ee.Reducer.min())
                stack = pixel_coordinates.addBands(image).updateMask(valid)

                result = (
                    stack.reduceRegions(
                        collection=patches,
                        reducer=reducer,
                        crs=crs,
                        crsTransform=GRID_TRANSFORM,
                        tileScale=4,
                    )
                    .select([*keys, "pixels"], retainGeometry=False)
                    .getInfo()
                )
                for feature in result["features"]:
                    properties = feature["properties"]
                    pixels = np.asarray(
                        properties.get("pixels") or [], dtype=np.float64
                    )
                    if (
                        pixels.shape != (25, len(BANDS) + 2)
                        or not np.isfinite(pixels).all()
                    ):
                        continue
                    if len(np.unique(pixels[:, :2], axis=0)) != 25:
                        continue
                    # Sort by grid row, then column, from the northwest corner.
                    order = np.lexsort((pixels[:, 0], pixels[:, 1]))
                    rows.extend(
                        (properties["plot_id"], properties["year"], pixel_id, *values)
                        for pixel_id, values in enumerate(pixels[order, 2:])
                    )
                progress.update(1)

    embeddings = pl.DataFrame(
        rows,
        schema={
            "plot_id": pl.String,
            "year": pl.Int64,
            "pixel_id": pl.Int64,
            **dict.fromkeys(BANDS, pl.Float64),
        },
        orient="row",
    )
    dataset = (
        embeddings.join(requests, on=keys, validate="m:1")
        .select(*keys, "longitude", "latitude", "pixel_id", *BANDS)
        .sort([*keys, "pixel_id"])
    )

    if dataset.is_empty():
        raise ValueError("No 50 m patches contain complete AlphaEarth data.")

    _write_dataset_csv(dataset, out_path)
    n_patches = dataset.select(pl.struct(keys).n_unique()).item()
    print(
        f"Saved {dataset.height:,} pixels for {n_patches:,} of {requests.height:,} plot-years to {out_path}."
    )
    return out_path


def prepare_aef_mean_dataset(
    aef_raw_data_path: Path = AEF_DIR / "aef_raw_2017_2024.csv",
    out_path: Path = AEF_DIR / "aef_mean_2017_2024.csv",
    force=False,
) -> Path:
    """
    Prepare AEF dataset with 50m x 50m squares (mean) around precise coordinates. <br>
    The output dataset columns are : `plot_id` | `year` | `longitude` | `latitude` | `A0, A1, ..., A63` <br>
    `force = True` recreates all, even if the output file already exists.
    """
    if not force and out_path.exists():
        return out_path

    keys = ["plot_id", "year"]
    coordinates = ["longitude", "latitude"]
    dataset = (
        pl.scan_csv(
            aef_raw_data_path,
            schema_overrides={
                "plot_id": pl.String,
                "year": pl.Int64,
                "pixel_id": pl.Int64,
                **dict.fromkeys([*coordinates, *BANDS], pl.Float64),
            },
        )
        .select(*keys, *coordinates, "pixel_id", *BANDS)
        .drop_nulls(keys)
        .group_by(keys)
        .agg(
            pl.col(coordinates).first(),
            pl.col(BANDS).mean(),
            complete=_complete_aef_patch(coordinates),
        )
        .filter(pl.col("complete"))
        .select(*keys, *coordinates, *BANDS)
        .sort(keys)
        .collect()
    )
    if dataset.is_empty():
        raise ValueError("No plot-years contain a complete 25-pixel AEF patch.")

    _write_dataset_csv(dataset, out_path)
    print(f"Saved mean embeddings for {dataset.height:,} plot-years to {out_path}.")
    return out_path


def _complete_aef_patch(coordinates: list[str]) -> pl.Expr:
    return (
        (pl.len() == 25)
        & (pl.col("pixel_id").n_unique() == 25)
        & (pl.struct(coordinates).n_unique() == 1)
        & pl.all_horizontal(
            pl.col("pixel_id").is_between(0, 24),
            pl.col([*coordinates, *BANDS]).is_finite(),
        )
        .fill_null(False)
        .all()
    )


def _write_dataset_csv(dataset: pl.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_path.parent, suffix=".csv", delete=False) as temp:
        temporary_path = Path(temp.name)

    try:
        dataset.write_csv(temporary_path)
        temporary_path.replace(out_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def prepare_comp_mean_dataset(
    icp_data_path: Path = ICP_AXEL_DIR / "icp_species_2017_2024.csv",
    aef_data_path: Path = AEF_DIR / "aef_mean_2017_2024.csv",
    out_path: Path = DATA_DIR / "composite_mean_species_2017_2024.csv",
    force=False,
) -> Path:
    """
    Prepare composite dataset -> observed taxon proportions and AEF features per plot-year. <br>
    The output dataset columns are :  `plot_id` | `longitude` | `latitude` | `tree_specie` | `year` | `proportion` <br>
    `force = True` recreates all, even if the output file already exists.
    """
    return _prepare_composite(
        icp_data_path, aef_data_path, out_path, raw=False, force=force
    )


def prepare_comp_raw_dataset(
    icp_data_path: Path = ICP_AXEL_DIR / "icp_species_2017_2024.csv",
    aef_data_path: Path = AEF_DIR / "aef_raw_2017_2024.csv",
    out_path: Path = DATA_DIR / "composite_raw_species_2017_2024.csv",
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
    aef = pl.read_csv(
        aef_data_path,
        columns=[*keys, *coordinates, *pixel_columns, *BANDS],
        schema_overrides={
            "plot_id": pl.String,
            "year": pl.Int64,
            **dict.fromkeys(pixel_columns, pl.Int64),
            **dict.fromkeys([*coordinates, *BANDS], pl.Float64),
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
        aef = aef.filter(pl.all_horizontal(pl.col([*coordinates, *BANDS]).is_finite()))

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
            *BANDS,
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
    composite_data_path: Path = DATA_DIR / "composite_mean_species_2017_2024.csv",
    out_path: Path = DATA_DIR / "focused_mean_species_2017_2024.csv",
    force=False,
) -> Path:
    """
    Write focused taxon proportions with the coordinates and AEF bands from the composite.
    Codes 20, 118, and 134 represent beech, Norway spruce, and Scots pine.
    Code 98 pools oak codes 48, 51, and 98. Code -1 represents all other taxa.
    Keep all plot-years after grouping, including those dominated by Other.
    Set force to regenerate the CSV.
    """
    return _prepare_focused_species(
        composite_data_path, out_path, raw=False, force=force
    )


def prepare_focused_raw_species(
    composite_data_path: Path = DATA_DIR / "composite_raw_species_2017_2024.csv",
    out_path: Path = DATA_DIR / "focused_raw_species_2017_2024.csv",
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
    embeddings = composite.select(*keys, *coordinates, *pixel_columns, *BANDS).unique()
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
            *BANDS,
        )
        .sort([*keys, *pixel_columns, "tree_specie"])
    )
    if dataset.is_empty():
        raise ValueError("No plot-years have grouped taxon proportions and AEF embeddings.")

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
        np.array_equal(pixels["patch_index"].to_numpy(), np.repeat(np.arange(requests.height), 25))
        and np.array_equal(pixels["pixel_id"].to_numpy(), np.tile(np.arange(25), requests.height))
    ):
        raise ValueError("Expected exactly one of each pixel ID (0 to 24) per plot-year.")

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


def _prepare_cc_gr():
    prepared = []
    cols_to_keep = [
        "date_survey",
        "code_country",
        "partner_code",
        "code_plot",
        "tree_number",
        "code_tree_species",
        "code_removal",
    ]

    START_DATE = pl.date(2017, 1, 1)
    END_DATE = pl.date(2025, 1, 1)

    # codes used by ICP to identify if the tree is alived
    ALIVE_CODES = [0, 1, 2, 3, 21, 22, 23, 24, 25, 29]

    # Load cc and gr datasets
    cc_df = pl.scan_csv(CC_PATH, separator=";")

    gr_df = pl.scan_csv(
        GR_PATH,
        separator=";",
        schema_overrides={"tree_number": pl.String},
    ).rename({"date_assessment": "date_survey"})

    # Merge the 2 datasests, keep only relevant columns and filter out on :
    # - date range (2017 - 2024)
    # - trees must be alive
    # - all ids must be non null.
    for ldf, columns in (
        (cc_df, cols_to_keep),
        (gr_df, [*cols_to_keep, "gr_plot_id"]),
    ):
        prepared.append(
            ldf.select(columns)
            .with_columns(
                pl.col("date_survey").str.to_date("%Y-%m-%d"),
                pl.col("tree_number").cast(pl.String),
                pl.col("code_removal").cast(pl.Int64),
            )
            .filter(
                pl.col("date_survey").is_between(START_DATE, END_DATE, closed="left"),
                pl.col("code_removal").is_in(ALIVE_CODES),
                pl.col("code_tree_species").is_not_null(),
                pl.col("tree_number").is_not_null(),
                pl.col("code_plot").is_not_null(),
            )
            .with_columns(year=pl.col("date_survey").dt.year())
            .drop("date_survey")
        )

    return pl.collect_all(prepared)


def _combine_cc_gr(cc_df, gr_df):

    # define key columns to identify each observation
    plot_keys = ["code_country", "partner_code", "code_plot"]
    gr_key = [*plot_keys, "gr_tree_number"]

    # plot_id has the following format : "XX.XXXX"
    plot_id = pl.concat_str(
        pl.col("code_country").str.zfill(2),
        pl.col("code_plot").str.zfill(4),
        separator=".",
    ).alias("plot_id")

    cc_df = cc_df.with_columns(
        pl.col(*plot_keys, "tree_number").cast(pl.String).str.strip_chars()
    ).with_columns(plot_id)

    gr_df = gr_df.with_columns(
        pl.col(*plot_keys, "tree_number", "gr_plot_id")
        .cast(pl.String)
        .str.strip_chars()
    ).with_columns(plot_id)

    # load si_tco dataset to join both cc and gr datasets
    tree_links = (
        pl.read_csv(
            SI_TCO_PATH,
            separator=";",
            infer_schema=False,
            columns=[*plot_keys, "cc_tree_number", "gr_tree_number"],
        )
        .with_columns(pl.all().str.strip_chars())
        .drop_nulls()
        .filter(
            ~pl.col("cc_tree_number").is_in(["", "0", "-99"]),
            ~pl.col("gr_tree_number").is_in(["", "0", "-99"]),
        )
        .unique()
        .filter(
            pl.len().over([*plot_keys, "cc_tree_number"]) == 1,
            pl.len().over(gr_key) == 1,
        )
    )

    # Combine cc and gr
    cc_df = cc_df.with_columns(
        tree_id=pl.concat_str("plot_id", pl.lit("CC"), "tree_number", separator=".")
    )

    gr_df = (
        gr_df.with_columns(
            n_subplots=pl.col("gr_plot_id").n_unique().over([*plot_keys, "tree_number"])
        )
        .join(
            tree_links,
            left_on=[*plot_keys, "tree_number"],
            right_on=gr_key,
            how="left",
            validate="m:1",
        )
        .with_columns(  # tree_id has the following format : <plot_id>.<CC|GR>.<tree_number>
            tree_id=pl.when(
                pl.col("cc_tree_number").is_not_null() & (pl.col("n_subplots") == 1)
            )
            .then(
                pl.concat_str("plot_id", pl.lit("CC"), "cc_tree_number", separator=".")
            )
            .otherwise(
                pl.concat_str(
                    "plot_id", pl.lit("GR"), "gr_plot_id", "tree_number", separator="."
                )
            )
        )
    )

    cols = ["plot_id", "tree_id", "year", "code_tree_species"]
    return pl.concat([cc_df.select(cols), gr_df.select(cols)], how="vertical_relaxed")


def _clean_conflicts(trees):
    """Removes duplicate from combined cc - gr"""
    key = ["plot_id", "tree_id", "year"]

    observations = trees.select(*key, "code_tree_species").unique()

    conflict_keys = (
        observations.group_by(key).len().filter(pl.col("len") > 1).select(key)
    )

    conflicts = observations.join(conflict_keys, on=key, how="semi")
    clean_trees = observations.join(conflict_keys, on=key, how="anti")

    return clean_trees


def _retrieve_coords(clean_trees):
    """Uses gdp dataset to retrieve longitude and latitude of each plot."""
    coords = (
        pl.read_csv(GPD_PATH, separator=";", infer_schema=False)
        .select(
            plot_id=pl.concat_str(
                pl.col("code_country").str.zfill(2),
                pl.col("code_plot").str.zfill(4),
                separator=".",
            ),
            longitude=pl.col("lon_epsg4326").cast(pl.Float64, strict=False),
            latitude=pl.col("lat_epsg4326").cast(pl.Float64, strict=False),
        )
        .drop_nulls()
        .join(clean_trees.select("plot_id").unique(), on="plot_id", how="semi")
        .unique()
    )

    species_df = (
        clean_trees.join(coords, on="plot_id", how="left", validate="m:1")
        .select(
            "tree_id", "plot_id", "longitude", "latitude", "code_tree_species", "year"
        )
        .sort(["plot_id", "tree_id", "year"])
    )

    return species_df


def _retrieve_precised_coords(species_df):
    keys = ["plot_id", "year"]

    # si_plt_precise_coords.csv holds precise coordinates, identified by plot_id.
    # Not all observtions have precise coordinates -> sacrifice a bit of data.
    precise_path = SI_TCO_PATH.parent / "adds" / "si_plt_precise_coords.csv"
    coordinate_table = (
        pl.read_csv(precise_path, separator=";", infer_schema=False)
        .select(
            plot_id=pl.concat_str(
                pl.col("code_country").str.zfill(2),
                pl.col("code_plot").str.zfill(4),
                separator=".",
            ),
            rounded_lon=dms_to_decimal("longitude", 180),
            rounded_lat=dms_to_decimal("latitude", 90),
            precise_lon=dms_to_decimal("longitude_precise", 180),
            precise_lat=dms_to_decimal("latitude_precise", 90),
        )
        .drop_nulls()
        .unique()
    )

    species_df = species_df.join(
        coordinate_table.select("plot_id", "precise_lon", "precise_lat"),
        on="plot_id",
        how="left",
        validate="m:1",
    )

    plot_years = species_df.select(*keys, "precise_lon", "precise_lat").unique()
    precise_plot_years = plot_years.drop_nulls(["precise_lon", "precise_lat"])

    print(
        f"Precise coordinates available for "
        f"{precise_plot_years['plot_id'].n_unique():,} of "
        f"{plot_years['plot_id'].n_unique():,} plots and "
        f"{precise_plot_years.height:,} of {plot_years.height:,} plot-years."
    )

    return species_df


if __name__ == "__main__":
    prepare_datasets()
