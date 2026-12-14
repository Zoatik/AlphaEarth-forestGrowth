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
    _write_dataset_csv,
)

GROWTH_PLOT_PATH = GR_PATH.with_name("gr_pli.csv")
ICP_DENSITY_PATH = ICP_AXEL_DIR / "icp_density_plot_years.csv"
ICP_DENSITY_TRANSITIONS_PATH = ICP_AXEL_DIR / "icp_density_transitions.csv"
COMPOSITE_DENSITY_PATH = DATA_DIR / "composite_density_2017_2024.csv"
COMPOSITE_DENSITY_TRANSITIONS_PATH = (
    DATA_DIR / "composite_density_transitions_2017_2024.csv"
)
START_YEAR, END_YEAR = 2017, 2024
KEYS = ["plot_id", "year"]
COORDS = ["longitude", "latitude"]
CATEGORY_COLUMNS = ["growth_plot", "design", "inventory_type"]
LAYOUT = ["growth_plot", "design", "area_ha"]
SURVEY_COLUMNS = [
    "date",
    "density",
    *LAYOUT,
    "inventory_type",
    "stem_count",
    "count_based_density",
    "corroborated",
]


def prepare_datasets(force: bool = False) -> dict[str, Path]:
    """Prepare ICP stem-density levels and inventory pairs, with and without AEF."""
    density_path = prepare_icp_density_dataset(force=force)
    transitions_path = prepare_density_transitions(force=force)
    composite_path = prepare_composite_density_dataset(density_path, force=force)
    composite_transitions_path = prepare_composite_density_transitions(
        transitions_path, force=force
    )
    return {
        "icp": density_path,
        "transitions": transitions_path,
        "composite": composite_path,
        "composite_transitions": composite_transitions_path,
    }


def prepare_icp_density_dataset(
    pli_path: Path = GROWTH_PLOT_PATH,
    out_path: Path = ICP_DENSITY_PATH,
    force: bool = False,
) -> Path:
    """
    Write one unambiguous stem density per plot and calendar year.
    Keep the reported density and a separate count-per-hectare check.
    Include all eligible years in the growth inventory export.
    """
    if out_path.is_file() and not force:
        return out_path

    annual = _annual_observations(_read_density_surveys(pli_path))
    if annual.is_empty():
        raise ValueError("No eligible annual ICP density observations.")

    _write_dataset_csv(annual, out_path)
    print(f"Saved {annual.height:,} plot-year density observations to {out_path}.")
    return out_path


def prepare_density_transitions(
    pli_path: Path = GROWTH_PLOT_PATH,
    out_path: Path = ICP_DENSITY_TRANSITIONS_PATH,
    force: bool = False,
) -> Path:
    """
    Write successive comparable density observations within each plot.
    Pair all retained inventory types and periodic inventories separately.
    Store the gap in calendar years and the signed change in stems/ha and percent.
    """
    if out_path.is_file() and not force:
        return out_path

    surveys = _read_density_surveys(pli_path)

    periodic = surveys.filter(pl.col("inventory_type") == "1")
    pairs = pl.concat(
        [
            _comparable_pairs(_annual_observations(surveys)).with_columns(
                pair_type=pl.lit("consecutive"),
            ),
            _comparable_pairs(_annual_observations(periodic)).with_columns(
                pair_type=pl.lit("periodic"),
            ),
        ]
    ).sort("pair_type", "plot_id", "start_year", "year")

    _write_dataset_csv(pairs, out_path)
    print(f"Saved {pairs.height:,} comparable density pairs to {out_path}.")
    return out_path


def prepare_composite_density_dataset(
    icp_data_path: Path | None = None,
    aef_data_path: Path | None = None,
    out_path: Path = COMPOSITE_DENSITY_PATH,
    force: bool = False,
) -> Path:
    """Write one row per ICP plot-year with density and a complete AEF summary."""
    if out_path.is_file() and not force:
        return out_path

    if icp_data_path is None:
        icp_data_path = prepare_icp_density_dataset()
    density = pl.read_csv(
        icp_data_path,
        schema_overrides={
            "plot_id": pl.String,
            **dict.fromkeys(CATEGORY_COLUMNS, pl.String),
        },
    )
    composite = density.join(
        _read_aef_summaries(aef_data_path), on=KEYS, validate="1:1"
    ).sort(KEYS)
    if composite.is_empty():
        raise ValueError("No ICP density plot-years have an AEF summary for 2017-2024.")

    _write_dataset_csv(composite, out_path)
    print(
        f"Saved {composite.height:,} plot-year density observations with AEF to {out_path}."
    )
    return out_path


def prepare_composite_density_transitions(
    transitions_path: Path | None = None,
    aef_data_path: Path | None = None,
    out_path: Path = COMPOSITE_DENSITY_TRANSITIONS_PATH,
    force: bool = False,
) -> Path:
    """Write comparable ICP inventory pairs with an AEF summary at each date."""
    if out_path.is_file() and not force:
        return out_path

    if transitions_path is None:
        transitions_path = prepare_density_transitions()
    categories = [
        *CATEGORY_COLUMNS,
        *(f"start_{column}" for column in CATEGORY_COLUMNS),
    ]
    transitions = pl.read_csv(
        transitions_path,
        schema_overrides={"plot_id": pl.String, **dict.fromkeys(categories, pl.String)},
    )
    aef = _read_aef_summaries(aef_data_path)
    for year, endpoint in (("start_year", "start"), ("year", "end")):
        features = aef.rename(
            {
                "year": year,
                **{
                    column: f"{column}_{endpoint}"
                    for column in [*COORDS, *AEF_SUMMARY_COLUMNS]
                },
            }
        )
        transitions = transitions.join(features, on=["plot_id", year], validate="m:1")

    transitions = transitions.sort("pair_type", "plot_id", "start_year", "year")
    _write_dataset_csv(transitions, out_path)
    print(
        f"Saved {transitions.height:,} density inventory pairs with AEF to {out_path}."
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
        columns=[*KEYS, *features],
        schema_overrides={"plot_id": pl.String, **dict.fromkeys(features, pl.Float64)},
    ).filter(
        pl.col("year").is_between(START_YEAR, END_YEAR),
        pl.all_horizontal(pl.col(features).is_finite()),
    )


def _read_density_surveys(path: Path) -> pl.DataFrame:
    return (
        pl.scan_csv(path, separator=";", infer_schema=False)
        .select(
            "code_country",
            "code_plot",
            "gr_plot_id",
            "code_gr_plot_design",
            "code_gr_inv_type",
            "date_observation",
            "total_plot_size",
            "trees_growth_plot",
            "trees_ha",
            "all_trees",
        )
        .with_columns(pl.all().str.strip_chars())
        .with_columns(
            plot_id=pl.concat_str(
                pl.col("code_country").str.zfill(2),
                pl.col("code_plot").str.zfill(4),
                separator=".",
            ),
            date=pl.col("date_observation").str.to_date("%Y-%m-%d", strict=False),
            density=pl.col("trees_ha").cast(pl.Float64, strict=False),
            area_ha=pl.col("total_plot_size").cast(pl.Float64, strict=False),
            stem_count=pl.col("trees_growth_plot").cast(pl.Float64, strict=False),
        )
        .filter(
            pl.col("all_trees") == "Y",
            pl.col("density").is_finite() & pl.col("density").gt(0),
            pl.col("date").is_not_null(),
            pl.all_horizontal(pl.col("code_country", "code_plot").str.len_chars() > 0),
        )
        .with_columns(year=pl.col("date").dt.year())
        .rename(
            {
                "gr_plot_id": "growth_plot",
                "code_gr_plot_design": "design",
                "code_gr_inv_type": "inventory_type",
            }
        )
        .with_columns(
            count_based_density=pl.when(
                (pl.col("design") == "1")
                & pl.col("area_ha").is_finite()
                & pl.col("area_ha").gt(0)
                & pl.col("stem_count").is_finite()
                & pl.col("stem_count").ge(0)
            ).then(pl.col("stem_count") / pl.col("area_ha"))
        )
        .with_columns(
            corroborated=(
                pl.col("stem_count").gt(0)
                & (
                    (pl.col("count_based_density") - pl.col("density")).abs()
                    <= pl.max_horizontal(pl.lit(2.0), 0.02 * pl.col("density"))
                )
            ).fill_null(False)
        )
        .select(*KEYS, *SURVEY_COLUMNS)
        .collect()
    )


def _annual_observations(surveys: pl.DataFrame) -> pl.DataFrame:
    return (
        surveys.sort("plot_id", "date", maintain_order=True)
        .group_by(KEYS)
        .agg(
            pl.col(SURVEY_COLUMNS).last(),
            density_values=pl.col("density").n_unique(),
            layout_values=pl.struct(LAYOUT).n_unique(),
        )
        .filter(pl.col("density_values") == 1)
        .drop("density_values")
        .sort(KEYS)
    )


def _comparable_pairs(observations: pl.DataFrame) -> pl.DataFrame:
    start_columns = ["year", *SURVEY_COLUMNS, "layout_values"]
    return (
        observations.sort(KEYS)
        .with_columns(
            pl.col(column).shift().over("plot_id").alias(f"start_{column}")
            for column in start_columns
        )
        .filter(
            pl.col("layout_values").eq(1),
            pl.col("start_layout_values").eq(1),
            pl.col("area_ha").is_finite() & pl.col("area_ha").gt(0),
            pl.all_horizontal(
                pl.col(column) == pl.col(f"start_{column}") for column in LAYOUT
            ),
        )
        .with_columns(
            gap=pl.col("year") - pl.col("start_year"),
            change_ha=pl.col("density") - pl.col("start_density"),
            counts_agree=pl.col("corroborated") & pl.col("start_corroborated"),
        )
        .with_columns(change_pct=100 * pl.col("change_ha") / pl.col("start_density"))
    )


if __name__ == "__main__":
    prepare_datasets()
