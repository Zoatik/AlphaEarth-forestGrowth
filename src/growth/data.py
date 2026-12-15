import sys
from pathlib import Path

import polars as pl

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import data as shared_data
from data import (
    AEF_SUMMARY_COLUMNS,
    DATA_DIR,
    GR_PATH,
    ICP_AXEL_DIR,
    MEAN_BANDS,
    _write_dataset_csv,
)

ICP_GROWTH_PATH = ICP_AXEL_DIR / "icp_growth_2017_2024.csv"
COMPOSITE_GROWTH_PATH = DATA_DIR / "composite_growth_2017_2024.csv"
COMPOSITE_GROWTH_STD_YEAR_PATH = DATA_DIR / "composite_growth_std_year_2017_2024.csv"
START_YEAR, END_YEAR = 2017, 2024
MAX_PERIOD_YEARS = 6
MIN_TREES = 10
COORDS = ["longitude", "latitude"]
PERIOD_KEYS = ["plot_id", "start_year", "end_year"]
AEF_PERIOD_KEYS = ["aef_start_year", "aef_end_year"]
AEF_DURATION = "aef_duration_years"
AEF_PERIOD_GROWTH = "growth_mm_aef_period"
TARGET = "growth_mm_year"
DELTA_BANDS = [f"{band}_delta" for band in MEAN_BANDS]
COSINE_DISTANCE = "aef_cosine_distance"
TREE_KEYS = ["plot_id", "partner_code", "gr_plot_id", "tree_number"]


def prepare_datasets(force: bool = False) -> dict[str, Path]:
    """Prepare ICP tree growth and AEF composites at period and annual scales."""
    icp_path = prepare_icp_growth_dataset(force=force)
    composite_path = prepare_composite_growth_dataset(icp_path, force=force)
    annual_path = prepare_composite_growth_std_year_dataset(force=force)
    return {
        "icp": icp_path,
        "composite": composite_path,
        "composite_std_year": annual_path,
    }


def prepare_icp_growth_dataset(
    gr_path: Path = GR_PATH,
    out_path: Path = ICP_GROWTH_PATH,
    force: bool = False,
) -> Path:
    """Write 4-6 year ICP tree intervals overlapping the AEF years."""
    if not force and _has_aef_period(out_path):
        return out_path

    pairs = _with_aef_period(_read_growth_pairs(gr_path))
    if pairs.is_empty():
        raise ValueError("No eligible ICP tree diameter pairs overlap the AEF years.")

    _write_dataset_csv(pairs, out_path)
    print(f"Saved {pairs.height:,} ICP tree growth intervals to {out_path}.")
    return out_path


def _has_aef_period(path: Path) -> bool:
    return path.is_file() and set(AEF_PERIOD_KEYS).issubset(
        pl.scan_csv(path, infer_schema=False).collect_schema()
    )


def _read_growth_pairs(path: Path) -> pl.DataFrame:
    return _pair_diameters(
        _read_diameters(path, START_YEAR - MAX_PERIOD_YEARS)
    ).filter(
        pl.col("end_year") > START_YEAR,
        pl.col("start_year") < END_YEAR,
    )


def _with_aef_period(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        aef_start_year=pl.max_horizontal("start_year", pl.lit(START_YEAR)),
        aef_end_year=pl.min_horizontal("end_year", pl.lit(END_YEAR)),
    )


def _pair_diameters(observations: pl.LazyFrame) -> pl.DataFrame:
    return (
        observations.sort(*TREE_KEYS, "date")
        .with_columns(
            pl.col("date", "diameter_cm", "diameter_method", "code_tree_species")
            .shift()
            .over(TREE_KEYS)
            .name.prefix("start_"),
        )
        .filter(
            pl.col("code_tree_species") == pl.col("start_code_tree_species"),
            pl.col("start_diameter_method").is_null()
            | pl.col("diameter_method").is_null()
            | (pl.col("diameter_method") == pl.col("start_diameter_method")),
        )
        .with_columns(
            duration_years=(pl.col("date") - pl.col("start_date")).dt.total_days()
            / 365.25,
        )
        .filter(pl.col("duration_years").is_between(4, MAX_PERIOD_YEARS))
        .with_columns(
            growth_mm_year=10
            * (pl.col("diameter_cm") - pl.col("start_diameter_cm"))
            / pl.col("duration_years"),
            start_year=pl.col("start_date").dt.year(),
            end_year=pl.col("date").dt.year(),
            tree_id=pl.concat_str(
                "plot_id",
                pl.lit("GR"),
                "partner_code",
                "gr_plot_id",
                "tree_number",
                separator=".",
            ),
        )
        .filter((pl.col(TARGET) / 10 / pl.col("start_diameter_cm")).is_between(0, 0.10))
        .sort("date", "start_date")
        .unique(subset=[*PERIOD_KEYS, "tree_id"], keep="last")
        .select(
            *PERIOD_KEYS,
            "tree_id",
            "partner_code",
            "gr_plot_id",
            "tree_number",
            "code_tree_species",
            "start_date",
            pl.col("date").alias("end_date"),
            "start_diameter_cm",
            pl.col("diameter_cm").alias("end_diameter_cm"),
            "start_diameter_method",
            pl.col("diameter_method").alias("end_diameter_method"),
            "duration_years",
            TARGET,
        )
        .sort(*PERIOD_KEYS, "tree_id")
        .collect()
    )


def prepare_composite_growth_dataset(
    icp_data_path: Path | None = None,
    aef_data_path: Path | None = None,
    out_path: Path = COMPOSITE_GROWTH_PATH,
    force: bool = False,
) -> Path:
    """Write plot growth with AEF at both bounds of the overlapping period."""
    if not force and _has_aef_period(out_path):
        return out_path

    if icp_data_path is None:
        icp_data_path = prepare_icp_growth_dataset()

    pairs = pl.read_csv(icp_data_path, schema_overrides={"plot_id": pl.String})
    plots = _with_aef_period(_plot_growth(pairs)).filter(
        pl.col("aef_start_year") < pl.col("aef_end_year")
    )
    features = [*COORDS, *AEF_SUMMARY_COLUMNS]
    aef = _read_aef_summaries(aef_data_path)
    for endpoint in ("start", "end"):
        year = f"aef_{endpoint}_year"
        plots = plots.join(
            aef.rename(
                {
                    "year": year,
                    **{column: f"{column}_{endpoint}" for column in features},
                }
            ),
            on=["plot_id", year],
            validate="m:1",
        )

    if plots.is_empty():
        raise ValueError(
            "No ICP growth plot-periods have enough trees and AEF at both dates."
        )
    if plots.select(
        pl.any_horizontal(
            pl.col(f"{column}_start") != pl.col(f"{column}_end") for column in COORDS
        ).any()
    ).item():
        raise ValueError("Plot coordinates differ between the two AEF years.")

    start_bands = [f"{band}_start" for band in MEAN_BANDS]
    end_bands = [f"{band}_end" for band in MEAN_BANDS]
    composite = (
        plots.drop(*(f"{column}_end" for column in COORDS))
        .rename({f"{column}_start": column for column in COORDS})
        .with_columns(
            (pl.col("aef_end_year") - pl.col("aef_start_year")).alias(AEF_DURATION),
            *_aef_change(start_bands, end_bands),
        )
        .with_columns((pl.col(TARGET) * pl.col(AEF_DURATION)).alias(AEF_PERIOD_GROWTH))
        .sort(PERIOD_KEYS)
    )
    _write_dataset_csv(composite, out_path)
    print(f"Saved {composite.height:,} plot growth intervals with AEF to {out_path}.")
    return out_path


def prepare_composite_growth_std_year_dataset(
    gr_path: Path = GR_PATH,
    aef_data_path: Path | None = None,
    out_path: Path = COMPOSITE_GROWTH_STD_YEAR_PATH,
    force: bool = False,
) -> Path:
    """Annualize growth for every eligible ICP interval overlapping 2018-2024."""
    if out_path.is_file() and not force:
        return out_path

    return _write_annual_growth(
        _plot_growth(_read_growth_pairs(gr_path)),
        _read_aef_summaries(aef_data_path),
        out_path,
    )


def _plot_growth(pairs: pl.DataFrame) -> pl.DataFrame:
    return (
        pairs.group_by(PERIOD_KEYS)
        .agg(
            pl.col(TARGET).median(),
            n_trees=pl.len(),
            median_duration_years=pl.col("duration_years").median(),
        )
        .filter(pl.col("n_trees") >= MIN_TREES)
    )


def _write_annual_growth(
    plots: pl.DataFrame, aef: pl.DataFrame, out_path: Path
) -> Path:
    annual = plots.with_columns(
        year=pl.int_ranges(
            pl.max_horizontal(pl.col("start_year") + 1, START_YEAR + 1),
            pl.min_horizontal(pl.col("end_year"), END_YEAR) + 1,
        )
    ).explode("year")
    previous_bands = [f"{band}_previous" for band in MEAN_BANDS]
    previous = aef.select(
        "plot_id",
        (pl.col("year") + 1).alias("year"),
        *(pl.col(column).alias(f"{column}_previous") for column in COORDS),
        *(
            pl.col(band).alias(previous_band)
            for band, previous_band in zip(MEAN_BANDS, previous_bands)
        ),
    )
    annual = annual.join(aef, on=["plot_id", "year"], validate="m:1").join(
        previous, on=["plot_id", "year"], how="left", validate="m:1"
    )
    if annual.is_empty():
        raise ValueError("No annualized ICP growth rows have a matching AEF summary.")
    if (
        annual.select(
            pl.any_horizontal(
                pl.col(column) != pl.col(f"{column}_previous") for column in COORDS
            ).any()
        ).item()
        or annual.select("plot_id", *COORDS).unique().height
        != annual["plot_id"].n_unique()
    ):
        raise ValueError(
            "Plot coordinates differ across AEF years in a growth interval."
        )

    annual = (
        annual.with_columns(_aef_change(previous_bands, MEAN_BANDS))
        .drop(*previous_bands, *(f"{column}_previous" for column in COORDS))
        .sort(*PERIOD_KEYS, "year")
    )
    _write_dataset_csv(annual, out_path)
    print(
        f"Saved {annual.height:,} annualized growth observations with AEF to {out_path}."
    )
    return out_path


def _read_aef_summaries(path: Path | None) -> pl.DataFrame:
    if path is None:
        path = shared_data.DATASET_PATHS["aef_mean"]
        if not path.is_file():
            path = shared_data.prepare_datasets()["aef_mean"]
    features = [*COORDS, *AEF_SUMMARY_COLUMNS]
    return pl.read_csv(
        path,
        columns=["plot_id", "year", *features],
        schema_overrides={"plot_id": pl.String, **dict.fromkeys(features, pl.Float64)},
    ).filter(
        pl.all_horizontal(pl.col(features).is_finite()),
        pl.sum_horizontal(pl.col(MEAN_BANDS).pow(2)) > 0,
    )


def _aef_change(start_bands: list[str], end_bands: list[str]) -> list[pl.Expr]:
    start = [pl.col(band) for band in start_bands]
    end = [pl.col(band) for band in end_bands]
    dot = pl.sum_horizontal(left * right for left, right in zip(start, end))
    norm_product = (
        pl.sum_horizontal(value.pow(2) for value in start)
        * pl.sum_horizontal(value.pow(2) for value in end)
    ).sqrt()
    return [
        *(
            (right - left).alias(delta)
            for left, right, delta in zip(start, end, DELTA_BANDS)
        ),
        pl.when(norm_product > 0)
        .then(1 - (dot / norm_product).clip(-1, 1))
        .alias(COSINE_DISTANCE),
    ]


def _read_diameters(path: Path, start_year: int) -> pl.LazyFrame:
    return (
        pl.scan_csv(path, separator=";", infer_schema=False)
        .select(
            "code_country",
            "code_plot",
            "partner_code",
            "gr_plot_id",
            "tree_number",
            "code_tree_species",
            "date_assessment",
            "diameter",
            "code_diameter",
            "code_diameter_qc",
            "code_removal",
        )
        .with_columns(pl.all().str.strip_chars())
        .with_columns(
            plot_id=pl.concat_str(
                pl.col("code_country").str.zfill(2),
                pl.col("code_plot").str.zfill(4),
                separator=".",
            ),
            date=pl.col("date_assessment")
            .str.slice(0, 10)
            .str.to_date("%Y-%m-%d", strict=False),
            diameter_cm=pl.col("diameter").cast(pl.Float64, strict=False),
            diameter_method=pl.col("code_diameter"),
        )
        .filter(
            pl.col("date").dt.year() >= start_year,
            pl.col("diameter_cm").is_finite() & pl.col("diameter_cm").gt(0),
            pl.all_horizontal(
                pl.col(
                    "code_country",
                    "code_plot",
                    "partner_code",
                    "gr_plot_id",
                    "tree_number",
                    "code_tree_species",
                ).str.len_chars()
                > 0
            ),
            pl.all_horizontal(
                ~pl.col("tree_number", "code_tree_species").is_in(
                    ["0", "-99", "-9999"]
                ),
            ),
            pl.col("code_removal").is_null()
            | pl.col("code_removal").is_in(["0", "1", "2", "3"]),
            pl.col("code_diameter_qc").is_null()
            | pl.col("code_diameter_qc").is_in(["1", "2", "6", "7", "8"]),
            pl.col("diameter_method").is_null()
            | pl.col("diameter_method").is_in(["1", "2", "3", "4", "5", "6"]),
        )
        .group_by(*TREE_KEYS, "date")
        .agg(
            pl.col("diameter_cm", "code_tree_species").first(),
            pl.col("diameter_method").drop_nulls().first(),
            measurements=pl.struct("diameter_cm", "code_tree_species").n_unique(),
            methods=pl.col("diameter_method").drop_nulls().n_unique(),
        )
        .filter(pl.col("measurements") == 1, pl.col("methods") <= 1)
        .drop("measurements", "methods")
    )


if __name__ == "__main__":
    prepare_datasets()
