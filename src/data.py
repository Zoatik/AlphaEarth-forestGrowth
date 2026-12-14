from collections import defaultdict
from math import floor
from pathlib import Path
from tempfile import NamedTemporaryFile

import ee
import numpy as np
import polars as pl
from pyproj import Transformer
from tqdm.auto import tqdm

from utils import dms_to_decimal

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
ICP_DIR = DATA_DIR / "ICP"
ICP_AXEL_DIR = ICP_DIR / "axel"
AEF_DIR = DATA_DIR / "AEF"

CC_PATH = ICP_DIR / "595_cc_20260309084712" / "cc_trc.csv"
GR_PATH = ICP_DIR / "595_gr_20261112121624" / "gr_ipm.csv"
SI_TCO_PATH = ICP_DIR / "595_si_20260309085250" / "si_tco.csv"
GPD_PATH = ICP_DIR / "gpd_level_ii.csv"

AEF_DIR.mkdir(parents=True, exist_ok=True)
ICP_AXEL_DIR.mkdir(parents=True, exist_ok=True)


BANDS = [f"A{i:02d}" for i in range(64)]
MEAN_BANDS = [f"{band}_mean" for band in BANDS]

CRS = "EPSG:3035"  # meters
GRID_TRANSFORM = [10, 0, 0, 0, -10, 0]

DATASET_PATHS = {
    "icp": ICP_AXEL_DIR / "icp_species_2017_2024.csv",
    "aef_raw": AEF_DIR / "aef_raw_2017_2024.csv",
    "aef_mean": AEF_DIR / "aef_mean_2017_2024.csv",
}

AEF_SUMMARY_COLUMNS = [
    *MEAN_BANDS,
    *(f"{band}_median" for band in BANDS),
    *(f"{band}_std" for band in BANDS),
]


def prepare_datasets():
    """Prepare the shared ICP inventory and the raw and summarized AEF datasets."""
    icp_path = prepare_icp_dataset(DATASET_PATHS["icp"])
    aef_raw_path = prepare_aef_raw_dataset(icp_path, DATASET_PATHS["aef_raw"])
    aef_mean_path = prepare_aef_mean_dataset(aef_raw_path, DATASET_PATHS["aef_mean"])
    return {"icp": icp_path, "aef_raw": aef_raw_path, "aef_mean": aef_mean_path}


def prepare_icp_dataset(out_path: Path = DATASET_PATHS["icp"], force=False) -> Path:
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
    coords_df = _retrieve_coords(cleaned_trees)

    # Retrieve precise coordinates from si_plt_precise_coords.csv
    print("## Retrieving precise coordinates...")
    coords_df = _retrieve_precised_coords(coords_df)

    coords_df.write_csv(out_path)

    print(f"Species dataset saved to {out_path}.")

    return out_path


def prepare_aef_raw_dataset(
    icp_data_path: Path = DATASET_PATHS["icp"],
    out_path: Path = DATASET_PATHS["aef_raw"],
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
    aef_raw_data_path: Path = DATASET_PATHS["aef_raw"],
    out_path: Path = DATASET_PATHS["aef_mean"],
    force=False,
) -> Path:
    """
    Summarize the 25 pixels in each 50m x 50m AEF patch around precise coordinates.
    For each band, write its mean, median, and population standard deviation in
    columns suffixed with `_mean`, `_median`, and `_std`.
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
            pl.col(BANDS).mean().name.suffix("_mean"),
            pl.col(BANDS).median().name.suffix("_median"),
            pl.col(BANDS).std(ddof=0).name.suffix("_std"),
            complete=_complete_aef_patch(coordinates),
        )
        .filter(pl.col("complete"))
        .select(*keys, *coordinates, *AEF_SUMMARY_COLUMNS)
        .sort(keys)
        .collect()
    )
    if dataset.is_empty():
        raise ValueError("No plot-years contain a complete 25-pixel AEF patch.")

    _write_dataset_csv(dataset, out_path)
    print(f"Saved AEF pixel summaries for {dataset.height:,} plot-years to {out_path}.")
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
