from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent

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

CRS = "EPSG:3035"  # meters
GRID_TRANSFORM = [10, 0, 0, 0, -10, 0]
