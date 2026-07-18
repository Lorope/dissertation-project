import polars as pl
from pathlib import Path
from tqdm import tqdm
import pydicom
import re


def rename_dcm(datapath: Path) -> None:
    """
    Rename all dicom files to their SOPIUID for easier identification.
    """
    # Recursively iterate all files
    for path in tqdm(datapath.rglob("*")):
        if not path.is_file():
            continue
        if not path.name.endswith("dcm"):
            continue

        try:
            # Read DICOM (ignore pixel data for speed)
            ds = pydicom.dcmread(path, stop_before_pixels=True)

            # Get SOP Instance UID (unique per image)
            instance_uid = ds.SOPInstanceUID

            # Build new path (same folder, new name)
            new_path = path.with_name(f"{instance_uid}.dcm")

            # Avoid overwriting existing files
            if new_path.exists():
                # print(f"Skipping (exists): {new_path}")
                continue

            path.rename(new_path)

        except Exception as e:
            print(f"Skipping {path}: {e}")


def gather_file_data(datapath: Path) -> pl.DataFrame:
    """
    Read specified fields and information from all the dicom files in a given directory.
    """
    image_data: list[dict[str, str | int]] = []

    # Recursively iterate all files
    for path in tqdm(datapath.rglob("*")):
        if not path.is_file():
            continue
        if not path.name.endswith("dcm"):
            continue

        try:
            # Read DICOM (ignore pixel data for speed)
            ds = pydicom.dcmread(path, stop_before_pixels=True)

            # Get SOP Instance UID and other attributes
            instance_uid = ds.SOPInstanceUID
            series_uid = ds.SeriesInstanceUID
            study_uid = ds.StudyInstanceUID
            height = ds.Rows
            width = ds.Columns

            # Parse info from the folder name
            folder_name = path.parts[-4]
            pattern = r"^(Mass|Calc)-(Training|Test)_(P_\d+)_([A-Z]+)_([A-Z]+)(_\d+)?$"
            match = re.match(pattern, folder_name)
            if match:
                lesion_type = match.group(1)
                split = match.group(2)
                patient_id = match.group(3)
                side = match.group(4)
                view = match.group(5)
                try:
                    abnormality_id = int(match.group(6).removeprefix("_"))
                except AttributeError:
                    abnormality_id = 0
            else:
                raise ValueError

            image_data.append(
                {
                    "path": str(path),
                    "image_uid": instance_uid,
                    "series_uid": series_uid,
                    "study_uid": study_uid,
                    "patient_id": patient_id,
                    "side": side,
                    "view": view,
                    "lesion_type": lesion_type,
                    "split": split,
                    "height": height,
                    "width": width,
                    "abnormality_id": abnormality_id,
                }
            )

        except Exception as e:
            print(f"Skipping {path}: {e}")

    # Make df with all the data
    image_df = pl.DataFrame(image_data)
    return image_df


def assert_one_fm(image_df: pl.DataFrame) -> pl.DataFrame:
    """
    Prove that there is only one image per full-mammo folder.
    Returns DataFrame with column identifying full mammos.
    """
    # Make helper column to identify full mammo folders
    image_df = image_df.with_columns(full_mammo=pl.col("path").str.contains("full"))

    full_mammo_df = image_df.filter(pl.col("full_mammo"))

    full_mammo_df = full_mammo_df.with_columns(
        folder=pl.col("path").map_elements(
            lambda p: str(Path(p).parent), return_dtype=pl.String
        )
    )

    full_mammo_df = full_mammo_df.with_columns(
        files_in_folder=pl.col("folder").count().over("folder")
    )
    assert (full_mammo_df.filter(pl.col("files_in_folder") > 1)).height < 1

    return image_df


def assert_one_fm_per(image_df: pl.DataFrame, cols: list[str]) -> None:
    """
    Assert that for a given combination of values, there is always one and only one full mammo.
    """
    image_df = image_df.with_columns(
        (pl.col("full_mammo").sum().over(cols)).alias("full_mammos_per")
    )
    assert image_df.filter(pl.col("full_mammos_per") != 1).height < 1

    # Drop helper column
    image_df = image_df.drop("full_mammos_per")


def get_abnormality_masks(image_df: pl.DataFrame) -> pl.DataFrame:
    """
    Identify which images are masks, and drop any abnormalities that don't have masks.
    """

    # Group by patient_id, side, view, and lesion_type (which were earlier proven to have only one full mammo)
    # Get the width and height of the full mammo image for this group
    image_df = image_df.with_columns(
        pl.col("height")
        .filter(pl.col("full_mammo"))
        .first()
        .over(["patient_id", "side", "view", "lesion_type"])
        .alias("full_mammo_height")
    )
    image_df = image_df.with_columns(
        pl.col("width")
        .filter(pl.col("full_mammo"))
        .first()
        .over(["patient_id", "side", "view", "lesion_type"])
        .alias("full_mammo_width")
    )

    # If the height and width of an image that isn't a full mammo are the same
    # as the full mammo height and width, then it's a mask
    image_df = image_df.with_columns(
        (
            (~pl.col("full_mammo"))
            & (pl.col("width") == pl.col("full_mammo_width"))
            & (pl.col("height") == pl.col("full_mammo_height"))
        ).alias("mask")
    )

    # Drop helper columns
    image_df = image_df.drop(["full_mammo_height", "full_mammo_width"])

    # Get the number of marks per abnormality (uniquely identified by [patient_id, side, view, lesion_type, abnormality_id]])
    image_df = image_df.with_columns(
        pl.col("mask")
        # Exclude abnormality_id=0, since those are full mammos
        .filter(pl.col("abnormality_id") != 0)
        .sum()
        .over(["patient_id", "side", "view", "lesion_type", "split", "abnormality_id"])
        .alias("marks_per")
    )

    # Prove there are no abnormalities with more than one mask
    assert (
        image_df.filter(
            (pl.col("abnormality_id") != 0) & (pl.col("marks_per") > 1)
        ).height
        < 1
    )

    # Find the number of abnormalities with less than one mask
    # This could be due to mismatched dimensions
    n_abnormalities_with_mismatched_dimensions = (
        image_df.filter((pl.col("abnormality_id") != 0) & (pl.col("marks_per") < 1))
        .select(
            pl.col(
                ["patient_id", "side", "view", "lesion_type", "split", "abnormality_id"]
            )
        )
        .unique()
        .height
    )

    print(
        f"Dropping {n_abnormalities_with_mismatched_dimensions} abnormalities with rois mask dimensions mismatched with full mammo dimensions."
    )

    # Drop the mismatched abnormalities
    image_df = image_df.filter(
        ~((pl.col("abnormality_id") != 0) & (pl.col("marks_per") < 1))
    )
    # Delete the helper column
    image_df = image_df.drop("marks_per")

    return image_df


def gather_lesion_data() -> pl.DataFrame:
    """Read all the lesion dataframes and combine into one."""

    dfs = []
    for type in ["calc", "mass"]:
        for split in ["train", "test"]:
            df = pl.read_csv(f"data/{type}_case_description_{split}_set.csv").rename(
                {
                    "breast density": "breast_density",
                    "left or right breast": "side",
                    "image view": "view",
                    "abnormality id": "abnormality_id",
                },
                strict=False,
            )
            if split == "train":
                df = df.with_columns(pl.lit("Training").alias("split"))
            elif split == "test":
                df = df.with_columns(pl.lit("Test").alias("split"))

            df = df.drop(
                ["image file path", "cropped image file path", "ROI mask file path"]
            )
            dfs.append(df)

    lesions_df: pl.DataFrame = pl.concat(dfs, how="diagonal_relaxed")
    return lesions_df


def combine_lesions_image_data(
    image_df: pl.DataFrame, lesions_df: pl.DataFrame
) -> pl.DataFrame:
    """Combine the lesions data to the image data."""

    # Cast column to desired type for consistency when joining with lesions df
    image_df.cast({"abnormality_id": pl.Int64})

    # Separate out the masks and the full mammos
    masks_df = image_df.filter(pl.col("mask")).drop(["full_mammo", "mask"])
    full_mammos_df = image_df.filter(pl.col("full_mammo"))

    # Join the masks to the lesions
    combined_df = masks_df.join(
        lesions_df,
        on=["patient_id", "side", "view", "abnormality_id", "split"],
        validate="1:1",
        how="left",
    )

    # Add the paths to the full mammos for each lesion
    full_mammos_df = full_mammos_df.rename({"path": "full_mammo_path"}).drop(
        [
            "image_uid",
            "series_uid",
            "study_uid",
            "height",
            "width",
            "abnormality_id",
            "full_mammo",
            "mask",
        ]
    )
    combined_df = combined_df.join(
        full_mammos_df,
        on=["patient_id", "side", "view", "split", "lesion_type"],
        validate="m:1",
        how="left",
    )

    return combined_df


def load_combined_data(datapath: Path) -> pl.DataFrame:
    """
    Master data loading function.
    """
    if not Path("data/combined_df.csv").exists():
        rename_dcm(datapath)
        image_df = gather_file_data(datapath)
        image_df = assert_one_fm(image_df)
        cols = ["patient_id", "side", "view", "lesion_type"]
        assert_one_fm_per(image_df, cols)
        image_df = get_abnormality_masks(image_df)
        lesions_df = gather_lesion_data()
        combined_df = combine_lesions_image_data(image_df, lesions_df)
        # Filter out corrupt image
        combined_df = combined_df.filter(
            pl.col("full_mammo_path")
            != "data/CBIS-DDSM/Calc-Training_P_01625_RIGHT_CC/08-07-2016-DDSM-NA-45433/1.000000-full mammogram images-58998/1.3.6.1.4.1.9590.100.1.2.235912406812669717834554387820079246352.dcm"
        )
        combined_df.write_csv("data/combined_df.csv")
    else:
        print("Loading cached combined data.")
    combined_df = pl.read_csv("data/combined_df.csv")

    return combined_df
