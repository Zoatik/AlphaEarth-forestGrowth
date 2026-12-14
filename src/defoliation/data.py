import sys
from pathlib import Path

import polars as pl

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

import data as shared_data
from data import (
    AEF_SUMMARY_COLUMNS,
    CC_PATH,
    DATA_DIR,
    ICP_AXEL_DIR,
    MEAN_BANDS,
    _write_dataset_csv,
)

ICP_DEFOLIATION_PATH = ICP_AXEL_DIR / "icp_defoliation_2017_2024.csv"
ICP_TRANSITIONS_PATH = ICP_AXEL_DIR / "icp_defoliation_transitions_2017_2024.csv"
COMPOSITE_DEFOLIATION_PATH = DATA_DIR / "composite_defoliation_2017_2024.csv"
DEFOLIATION_CODES = [*range(0, 100, 5), 99]
CROWN_ASSESSMENT_STATUS_CODES = [1, 2, 3]


def prepare_datasets(force: bool = False) -> dict[str, Path]:
    """Prepare annual field observations, consecutive tree pairs, and plot transitions."""
    icp_path = prepare_icp_defoliation_dataset(force=force)
    transitions_path = prepare_defoliation_transitions(icp_path, force=force)
    aef_path = shared_data.DATASET_PATHS["aef_mean"]
    if not aef_path.is_file():
        aef_path = shared_data.prepare_datasets()["aef_mean"]
    composite_path = prepare_composite_defoliation_dataset(
        icp_path, transitions_path, aef_path, force=force
    )
    return {
        "icp": icp_path,
        "transitions": transitions_path,
        "composite": composite_path,
    }


def prepare_icp_defoliation_dataset(
    cc_path: Path = CC_PATH,
    out_path: Path = ICP_DEFOLIATION_PATH,
    force: bool = False,
) -> Path:
    """
    Write one valid crown defoliation score per tree and calendar year, 2017-2024.
    Keep living trees eligible for crown assessment (ICP removal codes 1-3).
    Keep the latest assessment when valid records agree on the score and taxon.
    Exclude conflicting tree-years and reserve standing dead trees for mortality analysis.
    """
    if out_path.is_file() and not force:
        return out_path

    ids = ["code_country", "partner_code", "code_plot", "tree_number"]
    observations = (
        pl.scan_csv(cc_path, separator=";", infer_schema=False)
        .select(
            *ids, "code_tree_species", "date_survey", "code_defoliation", "code_removal"
        )
        .with_columns(
            pl.col(ids).str.strip_chars(),
            pl.col("code_tree_species", "code_defoliation", "code_removal").cast(
                pl.Int64, strict=False
            ),
            pl.col("date_survey").str.to_date("%Y-%m-%d", strict=False),
        )
        .with_columns(year=pl.col("date_survey").dt.year())
        .filter(
            pl.all_horizontal(pl.col(ids).str.len_chars() > 0),
            pl.col("year").is_between(2017, 2024),
            pl.col("code_defoliation").is_in(DEFOLIATION_CODES),
            pl.col("code_removal").is_in(CROWN_ASSESSMENT_STATUS_CODES),
            pl.col("code_tree_species").is_not_null(),
        )
        .with_columns(
            plot_id=pl.concat_str(
                pl.col("code_country").str.zfill(2),
                pl.col("code_plot").str.zfill(4),
                separator=".",
            )
        )
        .with_columns(
            tree_id=pl.concat_str(
                "plot_id", pl.lit("CC"), "partner_code", "tree_number", separator="."
            )
        )
        .group_by("plot_id", "tree_id", "year")
        .agg(
            pl.col("date_survey").max(),
            pl.col("code_tree_species").first(),
            defoliation=pl.col("code_defoliation").first(),
            n_scores=pl.col("code_defoliation").n_unique(),
            n_taxa=pl.col("code_tree_species").n_unique(),
        )
        .filter(pl.col("n_scores") == 1, pl.col("n_taxa") == 1)
        .drop("n_scores", "n_taxa")
        .sort("plot_id", "tree_id", "year")
        .collect()
    )
    if observations.is_empty():
        raise ValueError("No valid annual ICP crown defoliation observations.")
    _write_dataset_csv(observations, out_path)
    print(f"Saved {observations.height:,} annual tree observations to {out_path}.")
    return out_path


def prepare_defoliation_transitions(
    icp_data_path: Path = ICP_DEFOLIATION_PATH,
    out_path: Path = ICP_TRANSITIONS_PATH,
    force: bool = False,
) -> Path:
    """Write consecutive annual pairs for the same tree and taxon, with signed changes."""
    if out_path.is_file() and not force:
        return out_path

    keys = ["plot_id", "tree_id", "code_tree_species"]
    observations = pl.read_csv(
        icp_data_path, schema_overrides={"plot_id": pl.String, "tree_id": pl.String}
    )
    start = observations.select(
        *keys,
        pl.col("year").alias("year_start"),
        (pl.col("year") + 1).alias("year_end"),
        pl.col("date_survey").alias("date_start"),
        pl.col("defoliation").alias("defoliation_start"),
    )
    end = observations.select(
        *keys,
        pl.col("year").alias("year_end"),
        pl.col("date_survey").alias("date_end"),
        pl.col("defoliation").alias("defoliation_end"),
    )
    transitions = (
        start.join(end, on=[*keys, "year_end"], validate="1:1")
        .with_columns(
            defoliation_delta=pl.col("defoliation_end") - pl.col("defoliation_start")
        )
        .sort("plot_id", "year_start", "tree_id")
    )
    if transitions.is_empty():
        raise ValueError("No trees have defoliation observations in consecutive years.")
    _write_dataset_csv(transitions, out_path)
    print(f"Saved {transitions.height:,} annual tree transitions to {out_path}.")
    return out_path


def prepare_composite_defoliation_dataset(
    icp_data_path: Path = ICP_DEFOLIATION_PATH,
    transitions_path: Path = ICP_TRANSITIONS_PATH,
    aef_data_path: Path = shared_data.DATASET_PATHS["aef_mean"],
    out_path: Path = COMPOSITE_DEFOLIATION_PATH,
    force: bool = False,
) -> Path:
    """
    Write one row per plot, consecutive year pair, and ICP taxon code.
    Count and aggregate trees within each taxon. Repeat the plot-level AEF features
    across taxa at both endpoints and for the end-minus-start difference.
    """
    if out_path.is_file() and not force:
        if "code_tree_species" in pl.scan_csv(out_path).collect_schema():
            return out_path

    taxon = "code_tree_species"
    transition_keys = ["plot_id", "year_start", "year_end", taxon]
    counts = (
        pl.read_csv(icp_data_path, schema_overrides={"plot_id": pl.String})
        .group_by("plot_id", "year", taxon)
        .len(name="n_trees")
    )
    plots = (
        pl.read_csv(transitions_path, schema_overrides={"plot_id": pl.String})
        .group_by(transition_keys)
        .agg(
            n_trees_paired=pl.len(),
            defoliation_start=pl.col("defoliation_start").mean(),
            defoliation_end=pl.col("defoliation_end").mean(),
            defoliation_delta=pl.col("defoliation_delta").mean(),
            defoliation_delta_median=pl.col("defoliation_delta").median(),
        )
    )
    coordinates = ["longitude", "latitude"]
    aef = pl.read_csv(
        aef_data_path,
        columns=["plot_id", "year", *coordinates, *AEF_SUMMARY_COLUMNS],
        schema_overrides={
            "plot_id": pl.String,
            "year": pl.Int64,
            **dict.fromkeys([*coordinates, *AEF_SUMMARY_COLUMNS], pl.Float64),
        },
    ).filter(
        pl.all_horizontal(pl.col([*coordinates, *AEF_SUMMARY_COLUMNS]).is_finite())
    )
    for endpoint in ("start", "end"):
        year = f"year_{endpoint}"
        plots = plots.join(
            counts.rename({"year": year, "n_trees": f"n_trees_{endpoint}"}),
            on=["plot_id", year, taxon],
            validate="m:1",
        ).join(
            aef.rename(
                {
                    "year": year,
                    **{
                        column: f"{column}_{endpoint}"
                        for column in (*coordinates, *AEF_SUMMARY_COLUMNS)
                    },
                }
            ),
            on=["plot_id", year],
            validate="m:1",
        )

    if plots.is_empty():
        raise ValueError(
            "No plot-year pairs have defoliation changes and AEF at both dates."
        )
    if plots.select(
        pl.any_horizontal(
            pl.col(f"{column}_start") != pl.col(f"{column}_end")
            for column in coordinates
        ).any()
    ).item():
        raise ValueError("Plot coordinates differ between the two AEF years.")

    dataset = (
        plots.rename({f"{column}_start": column for column in coordinates})
        .select(
            "plot_id",
            *coordinates,
            "year_start",
            "year_end",
            taxon,
            "n_trees_start",
            "n_trees_end",
            "n_trees_paired",
            "defoliation_start",
            "defoliation_end",
            "defoliation_delta",
            "defoliation_delta_median",
            *[
                f"{column}_{endpoint}"
                for endpoint in ("start", "end")
                for column in AEF_SUMMARY_COLUMNS
            ],
            *[
                (pl.col(f"{column}_end") - pl.col(f"{column}_start")).alias(
                    f"{column}_delta"
                )
                for column in AEF_SUMMARY_COLUMNS
            ],
        )
        .sort(transition_keys)
    )
    _write_dataset_csv(dataset, out_path)
    print(f"Saved {dataset.height:,} plot-taxon transitions with AEF to {out_path}.")
    return out_path


def load_defoliation_plot_years() -> pl.DataFrame:
    """Load annual plot targets and AEF for the target year and two prior years."""
    icp_path = prepare_icp_defoliation_dataset()
    aef_path = shared_data.DATASET_PATHS["aef_mean"]
    if not aef_path.is_file():
        aef_path = shared_data.prepare_datasets()["aef_mean"]

    keys = ["plot_id", "year"]
    targets = (
        pl.read_csv(icp_path, schema_overrides={"plot_id": pl.String})
        .group_by(keys)
        .agg(n_trees=pl.len(), defoliation=pl.col("defoliation").mean())
    )
    aef = pl.read_csv(
        aef_path,
        columns=[*keys, *MEAN_BANDS],
        schema_overrides={
            "plot_id": pl.String,
            **dict.fromkeys(MEAN_BANDS, pl.Float64),
        },
    ).filter(pl.all_horizontal(pl.col(MEAN_BANDS).is_finite()))
    plot_years = targets.join(aef, on=keys, how="left", validate="1:1")
    for lag in (1, 2):
        history = aef.select(
            "plot_id",
            (pl.col("year") + lag).alias("year"),
            *[pl.col(band).alias(f"{band}_lag{lag}") for band in MEAN_BANDS],
        )
        plot_years = plot_years.join(history, on=keys, how="left", validate="1:1")
    return plot_years.sort(keys)


if __name__ == "__main__":
    prepare_datasets()
