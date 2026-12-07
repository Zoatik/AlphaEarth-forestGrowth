from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA_DIR = ROOT / "data" / "AEF" / "forest_coverage"
DATA_DIR.mkdir(parents=True, exist_ok=True)

YEAR = 2021
SEED = 42
BANDS = [f"A{i:02d}" for i in range(64)]

CRS = "EPSG:3035"  # meters
GRID_TRANSFORM = [10, 0, 0, 0, -10, 0]
