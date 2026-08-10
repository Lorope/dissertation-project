"""Constants for save paths, etc."""

from pathlib import Path

from types import MappingProxyType


PROJECT_PATH = Path.cwd()
CBIS_DDSM_R_CSV_PATH = (
    PROJECT_PATH / "cbis-ddsm-r/data/CBIS-DDSM-R/csv/cbis-ddsm-r-dataset.csv"
)

ARTIFACTS_PATH = PROJECT_PATH / "artifacts/"
SAVED_DATA_PATH = ARTIFACTS_PATH / "data/"


class ModelDefaultParams:
    ALEPH = MappingProxyType(
        {
            "minpos": 8,
            "caching": "true",
            "lazy_negs": "true",
        }
    )
    CATBOOST = MappingProxyType({"another_placeholder": False})
    RANDOMFOREST = MappingProxyType({"placeholder": False})
    RULEFIT = MappingProxyType({"placeholder": True})


class ModelParamGrid:
    ALEPH = MappingProxyType(
        {
            "aleph__search": ["bf", "heuristic"],
            "aleph__minacc": [0.65, 0.70],
            "aleph__clauselength": [3, 5],
            "aleph__evalfn": ["coverage", "laplace", "compression", "wracc", "auto_m"],
            "aleph__noise": [3, 10, 30, 50],
        }
    )


class BinningDefaultParams:
    OPTBIN = MappingProxyType(
        {
            "max_n_bins": 5,
        }
    )
    EAB = MappingProxyType({"k": 2})
