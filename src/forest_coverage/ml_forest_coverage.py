from pathlib import Path

import ee
import numpy as np
import pandas as pd
import sys

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
from forest_coverage.constants import *


def make_patches(region_id, lon, lat, transformer):
    """
    Select 250 random patchs per region.
    Region is defined by a square of 80 x 80 km centered on lon, lat.
    Each patch is at least 500 m away from another.
    Return features and area of the patchs.
    """
    x0, y0 = transformer.transform(lon, lat)
    rng = np.random.default_rng(SEED)

    # 80 x 80 possibilities / 500 m sep.
    offsets = np.arange(-20_000, 20_000, 500)
    grid_x, grid_y = np.meshgrid(offsets, offsets)
    selected = rng.choice(grid_x.size, size=250, replace=False)

    features = []

    for patch_number, index in enumerate(selected):
        # Align to the grid (10 m)
        x = np.floor((x0 + grid_x.ravel()[index]) / 10) * 10
        y = np.floor((y0 + grid_y.ravel()[index]) / 10) * 10

        geometry = ee.Geometry.Rectangle(
            [float(x - 50), float(y - 50), float(x + 60), float(y + 60)],
            proj=CRS,
            geodesic=False,
        )

        features.append(
            ee.Feature(
                geometry,
                {
                    "patch_id": f"{region_id}_{patch_number:03d}",
                    "region_id": region_id,
                    "x": float(x + 5),
                    "y": float(y + 5),
                    "year": YEAR,
                },
            )
        )

    # Whole englobing area (square) + 2 x 500 (space between patchs)
    area = ee.Geometry.Rectangle(
        [x0 - 21_000, y0 - 21_000, x0 + 21_000, y0 + 21_000],
        proj=CRS,
        geodesic=False,
    )

    return ee.FeatureCollection(features), area


def extract_region(region_id, lon, lat, aef_collection, worldcover, transformer):
    """
    Create the region data table forest coverage (WorldCover) + embeddings values (AEF)
    """

    # Avoid recreating the table when already there
    cache_file = DATA_DIR / f"{region_id}_{YEAR}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)

    patches, area = make_patches(region_id, lon, lat, transformer)
    embeddings = aef_collection.filterBounds(area).mosaic()

    valid = embeddings.mask().reduce(ee.Reducer.min()).And(worldcover.mask())

    # Layer 10 from worldcover is used for tree coverage
    stack = (
        embeddings.updateMask(valid)
        .addBands(worldcover.eq(10).rename("tree_fraction").updateMask(valid))
        .addBands(valid.unmask(0, False).rename("valid_fraction"))
    )

    summaries = stack.reduceRegions(
        collection=patches,
        reducer=ee.Reducer.mean(),
        crs=CRS,
        crsTransform=GRID_TRANSFORM,
        tileScale=4,
    )

    columns = [
        "patch_id",
        "region_id",
        "x",
        "y",
        "year",
        "tree_fraction",
        "valid_fraction",
        *BANDS,
    ]

    result = summaries.select(columns, retainGeometry=False).getInfo()

    table = pd.DataFrame(
        [feature["properties"] for feature in result["features"]]
    ).reindex(columns=columns)

    table.to_csv(cache_file, index=False)
    return table
