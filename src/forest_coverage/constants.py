from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIXEL_M = 10
DATA_DIR = ROOT / "data" / "AEF" / "forest_coverage" / f"{PIXEL_M}m"
DATA_DIR.mkdir(parents=True, exist_ok=True)

YEAR = 2021
SEED = 42
BANDS = [f"A{i:02d}" for i in range(64)]

CRS = "EPSG:3035"  # meters
GRID_TRANSFORM = [PIXEL_M, 0, 0, 0, -PIXEL_M, 0]
