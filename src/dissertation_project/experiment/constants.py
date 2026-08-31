"""Constants for save paths, model params, etc."""

from collections.abc import Mapping
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

PROJECT_PATH = Path.cwd()
CBIS_DDSM_R_CSV_PATH = (
    PROJECT_PATH / "cbis-ddsm-r/data/CBIS-DDSM-R/csv/cbis-ddsm-r-dataset.csv"
)

ARTIFACTS_PATH = PROJECT_PATH / "artifacts/"
SAVED_DATA_PATH = ARTIFACTS_PATH / "data/"
SAVED_MODELS_PATH = ARTIFACTS_PATH / "models/"
SAVED_RESULTS_PATH = ARTIFACTS_PATH / "results/"
SAVED_EXAMPLES_PATH = SAVED_RESULTS_PATH / "examples/"
# The type of lesion to exclude
DEFAULT_EXCLUDE_LESION_TYPE = "calc"

# Path to the per-row ROI retention audit, which excludes rows for which their
# ROI masks overlap with zeroed pixels.
ROI_RETENTION_AUDIT_PATH = SAVED_DATA_PATH / "roi_retention_audit.csv"
# Lower threshold for percentage of zeroed pixels in ROI to be considered invalid.
MIN_ROI_RETENTION: float = 1.0

# The paths to the preprocessed mammograms and ROI masks
PROCESSED_IMG_ROOT = PROJECT_PATH / "cbis-ddsm-r/data/CBIS-DDSM-R/img"
RAW_IMG_ROOT = PROJECT_PATH / "cbis-ddsm-r/data/.CBIS-DDSM/img"

# All metadata columns
METADATA_COLS = (
    "patient_id",
    "breast_laterality",
    "image_view",
    "abnormality_id",
    "mass_shape",
    "mass_margins",
    "subtlety",
    "pathology",
)

# Only vary these if using radiomics
RADIOMICS_ONLY_GRID_KEYS = ("threshold__threshold", "corr_filter__threshold")


class ModelDefaultParams:
    ALEPH = MappingProxyType(
        {
            "minpos": 8,
            "caching": "true",
            "lazy_negs": "true",
        }
    )
    CATBOOST = MappingProxyType(
        {
            "random_seed": 0,
            "verbose": False,
            "iterations": 500,
            # Recommended by CatBoost for small amounts of data
            # (https://catboost.ai/docs/en/references/training-parameters/common#boosting_type)
            "boosting_type": "Ordered",
            # Gridsearch is already parallelised
            "thread_count": 1,
        }
    )
    RANDOMFOREST = MappingProxyType(
        {
            "n_estimators": 500,
            "random_state": 0,
            "n_jobs": 1,
        }
    )
    RULEFIT = MappingProxyType(
        {
            # Only produce rules
            "include_linear": False,
            "random_state": 0,
        }
    )
    SVC = MappingProxyType(
        {
            "random_state": 0,
            # Reduce calculations needed
            "probability": False,
            "cache_size": 1000,
            "max_iter": 500_000,
        }
    )
    PYGOL = MappingProxyType(
        {
            "io_path": Path("pygol_files"),
            # Timeout if a model takes >1 hour
            "learn_timeout": 3600,
            "pos_label": "MALIGNANT",
            # Entirely disable PyGol native binning
            "default_div": None,
            "tqdm_disable": True,
            # Keep it open
            "exact_literals": False,
            # TODO Find out what distinct does
            "distinct": True,
            "optimize": True,
            "verbose": False,
            # Keep entire bc, because clinical features being dropped could
            # be seriously detrimental.
            "reduce_bc": False,
        }
    )


# A clause admitted at exactly (min_pos, max_neg) has precision
# min_pos / (min_pos + max_neg). Pick that floor, then solve for max_neg.
_PYGOL_MIN_POS = (5, 10, 20, 40)
_PYGOL_BOUNDARY_PRECISION = (0.9, 0.8, 2 / 3)

_PYGOL_PAIRS = sorted(
    {
        (mp, round(mp * (1 - p) / p))
        for mp, p in product(_PYGOL_MIN_POS, _PYGOL_BOUNDARY_PRECISION)
    }
)


class ModelParamGrid:
    ALEPH = MappingProxyType(
        {
            "clf__search": ["bf", "heuristic"],
            "clf__minacc": [0.65, 0.70],
            "clf__clauselength": [3, 4, 5],
            "clf__evalfn": ["coverage", "laplace", "compression", "wracc", "auto_m"],
            "clf__noise": [3, 10, 30, 50],
            # Extra thresholding search
            "threshold__threshold": [0.05, 0.1],
            "corr_filter__threshold": [0.9, 0.95],
        }
    )
    CATBOOST = MappingProxyType(
        {
            "clf__depth": [4, 6],
            "clf__learning_rate": [0.03, 0.06, 0.1],
            "clf__l2_leaf_reg": [1, 3, 10],
            # 2  -> target-statistic (CTR) encoding for every column.
            # 10 -> one-hot the 5-level binned radiomics, CTR only for the
            #       higher-cardinality clinical columns.
            "clf__one_hot_max_size": [2, 10],
            "clf__max_ctr_complexity": [2, 4],
            "clf__boosting_type": ["Ordered", "Plain"],
            "clf__auto_class_weights": [None, "Balanced"],
            # Extra thresholding search
            "threshold__threshold": [0.05, 0.1],
            "corr_filter__threshold": [0.9, 0.95],
        }
    )
    RANDOMFOREST = MappingProxyType(
        {
            "clf__max_features": ["sqrt", 0.3, 0.5, None],
            "clf__min_samples_leaf": [1, 3, 5],
            "clf__class_weight": [None, "balanced", "balanced_subsample"],
            "clf__criterion": ["gini", "entropy"],
            # Extra thresholding search
            "threshold__threshold": [0.05, 0.1],
            "corr_filter__threshold": [0.9, 0.95],
        }
    )
    SVC = (
        MappingProxyType(
            {
                "clf__kernel": ["linear"],
                "clf__C": [0.01, 0.1, 1, 10, 100],
                "clf__class_weight": [None, "balanced"],
                # Extra thresholding search
                "threshold__threshold": [0.05, 0.1],
                "corr_filter__threshold": [0.9, 0.95],
            }
        ),
        MappingProxyType(
            {
                "clf__kernel": ["rbf"],
                "clf__C": [0.01, 0.1, 1, 10, 100],
                "clf__gamma": ["scale", 0.01, 0.1, 1],
                "clf__class_weight": [None, "balanced"],
                # Extra thresholding search
                "threshold__threshold": [0.05, 0.1],
                "corr_filter__threshold": [0.9, 0.95],
            }
        ),
        MappingProxyType(
            {
                "clf__kernel": ["poly"],
                "clf__degree": [2, 3, 4],
                "clf__C": [0.01, 0.1, 1, 10, 100],
                "clf__gamma": ["scale", 0.1],
                "clf__coef0": [0.0, 1.0],
                "clf__class_weight": [None, "balanced"],
                # Extra thresholding search
                "threshold__threshold": [0.05, 0.1],
                "corr_filter__threshold": [0.9, 0.95],
            }
        ),
        MappingProxyType(
            {
                "clf__kernel": ["sigmoid"],
                "clf__C": [0.01, 0.1, 1, 10, 100],
                "clf__gamma": ["scale", 0.01, 0.1, 1],
                "clf__coef0": [0.0, 1.0],
                "clf__class_weight": [None, "balanced"],
                # Extra thresholding search
                "threshold__threshold": [0.05, 0.1],
                "corr_filter__threshold": [0.9, 0.95],
            }
        ),
    )
    RULEFIT = MappingProxyType(
        {
            "clf__tree_size": [2, 4, 6, 8],
            "clf__max_rules": [10, 25, 50, 100, 200],
            # Learning rate
            "clf__memory_par": [0.01, 0.05, 0.1, 0.3],
            # Remove extra thresholding search bc it's too slow
        }
    )

    PYGOL: ClassVar[tuple[Mapping[str, tuple[int | float, ...]], ...]] = tuple(
        MappingProxyType(
            {
                "clf__min_pos": (mp,),
                "clf__max_neg": (mn,),
                # Any more than 3 takes too long
                "clf__max_literals": (2, 3),
                # Search is costly, so fix the thresholding
                "threshold__threshold": (0.1,),
                "corr_filter__threshold": (0.9,),
            }
        )
        for mp, mn in _PYGOL_PAIRS
    )


class BinningDefaultParams:
    OPTBIN = MappingProxyType(
        {
            "max_n_bins": 5,
        }
    )
    EAB = MappingProxyType({"k": 2})
