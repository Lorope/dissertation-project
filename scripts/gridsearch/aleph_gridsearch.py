import pickle
import warnings
from typing import cast

import numpy as np
import pandas as pd

from dissertation_project.constants import (
    BinningDefaultParams,
    ModelDefaultParams,
    SAVED_DATA_PATH,
)
from dissertation_project.pipeline import make_pipeline

warnings.filterwarnings(
    "ignore",
    message=".*force_all_finite.*",
    category=FutureWarning,
)


def load_data() -> dict[str, pd.DataFrame | pd.Series | np.ndarray | list[str]]:
    try:
        X_train: pd.DataFrame = pd.read_pickle(SAVED_DATA_PATH / "X_train.pkl")
        y_train: pd.Series = pd.read_pickle(SAVED_DATA_PATH / "y_train.pkl")
        train_idx: np.ndarray = np.load(SAVED_DATA_PATH / "train_idx.npy")

        X_test: pd.DataFrame = pd.read_pickle(SAVED_DATA_PATH / "X_test.pkl")
        y_test: pd.Series = pd.read_pickle(SAVED_DATA_PATH / "y_test.pkl")
        test_idx: np.ndarray = np.load(SAVED_DATA_PATH / "test_idx.npy")
        with open(SAVED_DATA_PATH / "radiomics_cols.pkl", "rb") as f:
            radiomics_cols: list[str] = pickle.load(f)
        with open(SAVED_DATA_PATH / "clinical_cols.pkl", "rb") as f:
            clinical_cols: list[str] = pickle.load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{e}\nTry running `prepare_data.py` first.")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "train_idx": train_idx,
        "X_test": X_test,
        "y_test": y_test,
        "test_idx": test_idx,
        "radiomics_cols": radiomics_cols,
        "clinical_cols": clinical_cols,
    }


def run_gridsearch_fit(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    radiomics_cols: list[str],
    clinical_cols: list[str],
) -> None:
    pipe = make_pipeline(
        model="aleph",
        use_radiomics=True,
        use_clinical=True,
        bin_type="optbin",
        radiomics_cols=radiomics_cols,
        clinical_cols=clinical_cols,
        verbose=False,
        model_params=ModelDefaultParams.ALEPH,
        optbin_params=BinningDefaultParams.OPTBIN,
    )

    pipe.fit(X_train, y_train)


def run_aleph_gridsearch() -> None:
    data_dict = load_data()
    run_gridsearch_fit(
        X_train=cast(pd.DataFrame, data_dict["X_train"]),
        y_train=cast(pd.Series, data_dict["y_train"]),
        radiomics_cols=cast(list[str], data_dict["radiomics_cols"]),
        clinical_cols=cast(list[str], data_dict["clinical_cols"]),
    )


if __name__ == "__main__":
    run_aleph_gridsearch()
