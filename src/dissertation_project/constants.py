"""Constants for save paths, etc."""

from pathlib import Path

PROJECT_PATH = Path.cwd()
CBIS_DDSM_R_CSV_PATH = (
    PROJECT_PATH / "cbis-ddsm-r/data/CBIS-DDSM-R/csv/cbis-ddsm-r-dataset.csv"
)

ARTIFACTS_PATH = PROJECT_PATH / "artifacts/"
SAVED_DATA_PATH = ARTIFACTS_PATH / "data/"
