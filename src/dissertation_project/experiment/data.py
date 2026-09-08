"""Split into X/y train/test, and save."""

import pickle
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from loguru import logger

from dissertation_project.experiment.constants import (
    CBIS_DDSM_R_CSV_PATH,
    DEFAULT_EXCLUDE_LESION_TYPE,
    MIN_ROI_RETENTION,
    OFFICIAL_SPLIT_COL,
    ROI_RETENTION_AUDIT_PATH,
    SAVED_DATA_PATH,
)

# The folder prefix on `image_file_path` records which of the four
# case-description files a lesion came from, and so which side of CBIS-DDSM's
# own partition it belongs to.
_OFFICIAL_SPLIT_PREFIXES = {
    "Mass-Training": "train",
    "Calc-Training": "train",
    "Mass-Test": "test",
    "Calc-Test": "test",
}


def official_split_membership(image_paths: pd.Series) -> pd.Series:
    """Map each row to "train"/"test" according to the split CBIS-DDSM ships."""
    membership = image_paths.str.split("_").str[0].map(_OFFICIAL_SPLIT_PREFIXES)
    unknown = image_paths[membership.isna()]
    if not unknown.empty:
        raise ValueError(
            f"{len(unknown)} rows have an unrecognised image path prefix, so their "
            f"official split cannot be determined, e.g. {unknown.iloc[0]!r}"
        )
    return membership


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

    # Keep which side of CBIS-DDSM's own partition each row falls on
    data[OFFICIAL_SPLIT_COL] = official_split_membership(data["image_file_path"])

    # Drop identifiers/paths that are not features
    data = data.drop(
        columns=[
            "lesion_id",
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
        if (
            ("original" not in c)
            and (c not in ["pathology", "patient_id", OFFICIAL_SPLIT_COL])
        )
    ]

    logger.info(
        f"{data.shape[0]} lesion-views, {len(radiomics_cols)} radiomics features"
    )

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

    membership = data[OFFICIAL_SPLIT_COL]
    X: pd.DataFrame = data.drop(columns=["patient_id", "pathology", OFFICIAL_SPLIT_COL])
    y: pd.Series = data["pathology"]
    groups = data["patient_id"]

    # CBIS-DDSM partitioned each lesion type separately, so a patient never
    # spans both sides within one type
    train_idx = np.flatnonzero(membership.to_numpy() == "train")
    test_idx = np.flatnonzero(membership.to_numpy() == "test")
    logger.info(
        f"Using the official CBIS-DDSM split: "
        f"{len(train_idx)} train / {len(test_idx)} test rows"
    )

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
