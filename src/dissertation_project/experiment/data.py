"""Split into X/y train/test, and save."""

import pickle
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import GroupShuffleSplit

from dissertation_project.experiment.constants import (
    CBIS_DDSM_R_CSV_PATH,
    DEFAULT_EXCLUDE_LESION_TYPE,
    MIN_ROI_RETENTION,
    ROI_RETENTION_AUDIT_PATH,
    SAVED_DATA_PATH,
)


def apply_roi_retention_exclusions(data: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where lesion ROI contains pixels zeroed by cbis-ddsm-r preprocessing.
    This is because radiomics would have been calculated over blank pixels,
    making them invalid.

    Also drops rows where mask is missing, unreadables, or the wrong shape.

    Uses the audit CSV created by `analysis/roi_retention.py`.
    """
    if not ROI_RETENTION_AUDIT_PATH.is_file():
        raise FileNotFoundError(
            f"{ROI_RETENTION_AUDIT_PATH} not found. Run `roi_retention.py` first."
        )
    audit = pd.read_csv(ROI_RETENTION_AUDIT_PATH, index_col="row_id")

    # Identify if the audit contains the latest data
    uncovered = data.index.difference(audit.index)
    if len(uncovered) > 0:
        raise ValueError("ROI retention audit is stale. Rerun the audit.")

    # Identify rows to drop (below thresh or invalid)
    bad = audit.index[
        (audit["mask_status"] != "ok")
        | (audit["retained_fraction"] < MIN_ROI_RETENTION)
    ].intersection(data.index)

    logger.info(
        f"Excluding {len(bad)}/{len(data)} rows with ROI retention "
        f"< {MIN_ROI_RETENTION} or an unusable mask"
    )
    return data.drop(index=bad)


def load_and_preprocess_data(exclude_lesion_types: str = "calc") -> pd.DataFrame:
    data = pd.read_csv(CBIS_DDSM_R_CSV_PATH, index_col="Unnamed: 0")

    # Drop lesions the preprocessing erased from the image
    data = apply_roi_retention_exclusions(data)

    # Drop null columns
    data = data.dropna(axis=1, how="all")
    # Fill missing values
    data = data.fillna("missing")

    # Coerce targets to two classes for Aleph (benign-without-callback counts as benign)
    data["pathology"] = data["pathology"].replace("BENIGN_WITHOUT_CALLBACK", "BENIGN")

    # Drop identifiers/paths that are not features
    data = data.drop(
        columns=[
            "abnormality_id",
            "assessment",
            "image_file_path",
            "ROI_mask_file_path",
            "cropped_image_file_path",
            "breast_laterality",
        ]
    )

    if exclude_lesion_types == "calc":
        data = data[data["abnormality_type"] != "calcification"]
        data = data.drop(columns=[c for c in data.columns if "calc" in c])
    elif exclude_lesion_types == "mass":
        data = data[data["abnormality_type"] == "calcification"]
        data = data.drop(columns=[c for c in data.columns if "mass" in c])
    else:
        raise ValueError(f"Invalid lesion type to exclude: {exclude_lesion_types}")

    data = data.drop(columns=["abnormality_type"])

    radiomics_cols = [c for c in data.columns if "original" in c]
    clinical_cols = [
        c
        for c in data.columns
        if (("original" not in c) and (c not in ["pathology", "patient_id"]))
    ]

    # TODO Change this to say "number of lesions in different views", unless doing true lesion-level
    logger.info(f"{data.shape[0]} lesions, {len(radiomics_cols)} radiomics features")

    with open(SAVED_DATA_PATH / "radiomics_cols.pkl", "wb") as f:
        pickle.dump(radiomics_cols, f)

    with open(SAVED_DATA_PATH / "clinical_cols.pkl", "wb") as f:
        pickle.dump(clinical_cols, f)

    logger.info(f"Saved `clinical_cols` and `radiomics_cols` to {SAVED_DATA_PATH}")

    return data


def split_data(data: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series | np.ndarray]:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_idx: np.ndarray
    test_idx: np.ndarray

    X: pd.DataFrame = data.drop(columns=["patient_id", "pathology"])
    y: pd.Series = data["pathology"]
    groups = data["patient_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=40)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    assert set(groups.iloc[train_idx]).isdisjoint(groups.iloc[test_idx]), (
        "Train and test indexes overlap. They should not."
    )

    # TODO Change this to say "number of lesions in different views", unless doing true lesion-level
    logger.info(f"train {len(X_train)} lesions, test {len(X_test)} lesions")
    logger.info(
        f"train: {y_train.value_counts().to_dict()}",
    )
    logger.info(f"test: {y_test.value_counts().to_dict()}")

    # Save data to disk
    X_train.to_pickle(SAVED_DATA_PATH / "X_train.pkl")
    y_train.to_pickle(SAVED_DATA_PATH / "y_train.pkl")
    np.save(SAVED_DATA_PATH / "train_idx.npy", train_idx)
    X_test.to_pickle(SAVED_DATA_PATH / "X_test.pkl")
    y_test.to_pickle(SAVED_DATA_PATH / "y_test.pkl")
    np.save(SAVED_DATA_PATH / "test_idx.npy", test_idx)
    groups.to_pickle(SAVED_DATA_PATH / "groups.pkl")

    logger.info(f"Data saved to {SAVED_DATA_PATH}.")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "train_idx": train_idx,
        "X_test": X_test,
        "y_test": y_test,
        "test_idx": test_idx,
        "groups": groups,
    }


def prepare_data(
    exclude_lesion_types: str = "calc",
) -> dict[str, pd.DataFrame | pd.Series | np.ndarray]:
    SAVED_DATA_PATH.mkdir(parents=True, exist_ok=True)
    return split_data(
        data=load_and_preprocess_data(exclude_lesion_types=exclude_lesion_types)
    )


def main() -> None:
    parser = ArgumentParser()

    parser.add_argument(
        "--exclude",
        type=str,
        default=DEFAULT_EXCLUDE_LESION_TYPE,
        choices=["calc", "mass"],
        help=("Which type of lesion should be excluded."),
    )
    args = parser.parse_args()

    prepare_data(exclude_lesion_types=args.exclude)


def load_preprocessed_data() -> dict[
    str, pd.DataFrame | pd.Series | np.ndarray | list[str]
]:
    try:
        X_train: pd.DataFrame = pd.read_pickle(SAVED_DATA_PATH / "X_train.pkl")
        y_train: pd.Series = pd.read_pickle(SAVED_DATA_PATH / "y_train.pkl")
        train_idx: np.ndarray = np.load(SAVED_DATA_PATH / "train_idx.npy")

        X_test: pd.DataFrame = pd.read_pickle(SAVED_DATA_PATH / "X_test.pkl")
        y_test: pd.Series = pd.read_pickle(SAVED_DATA_PATH / "y_test.pkl")
        test_idx: np.ndarray = np.load(SAVED_DATA_PATH / "test_idx.npy")

        groups: pd.Series = pd.read_pickle(SAVED_DATA_PATH / "groups.pkl")
        with open(SAVED_DATA_PATH / "radiomics_cols.pkl", "rb") as f:
            radiomics_cols: list[str] = pickle.load(f)
        with open(SAVED_DATA_PATH / "clinical_cols.pkl", "rb") as f:
            clinical_cols: list[str] = pickle.load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{e}\nTry running `data.py` first.")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "train_idx": train_idx,
        "X_test": X_test,
        "y_test": y_test,
        "test_idx": test_idx,
        "groups": groups,
        "radiomics_cols": radiomics_cols,
        "clinical_cols": clinical_cols,
    }


if __name__ == "__main__":
    main()
