"""
Audit how much of each lesion ROI survives the CBIS-DDSM-R preprocessing.

The preprocessing zeroes pixels within ROIs sometimes, which means the intensity
and texture features were partly computed over blank pixels.

For every row of the dataset CSV this script computes
``retained_fraction = count(mask > 0 & processed > 0) / count(mask > 0)``
and writes the per-row results to ``ROI_RETENTION_AUDIT_PATH``, which
`experiment.data` reads to exclude affected rows before the train/test split.
"""

import os
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pydicom.uid
from loguru import logger
from tqdm import tqdm

from dissertation_project.experiment.constants import (
    CBIS_DDSM_R_CSV_PATH,
    PROCESSED_IMG_ROOT,
    RAW_IMG_ROOT,
    ROI_RETENTION_AUDIT_PATH,
    SAVED_DATA_PATH,
)

METADATA_KEEP_COLS = ("patient_id", "image_view", "abnormality_type", "pathology")


def read_dicom(path: Path) -> np.ndarray:
    """Read a CBIS-DDSM DICOM as a 2D array."""
    dataset = pydicom.dcmread(path)
    # Lifted transfer syntax correction from `cbis-ddsm-r/preprocessing/image_utils.py`
    dataset.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
    image = np.asarray(dataset.pixel_array)
    if image.ndim > 2:
        image = image[:, :, 0]
    return image


def audit_row(job: tuple[int, str, str]) -> dict[str, int | float | str]:
    """Return the mask status and retained ROI fraction for one dataset row."""
    row_id, image_rel, mask_rel = job
    # Set default out row.
    out: dict[str, int | float | str] = {
        "row_id": row_id,
        "mask_status": "ok",
        "mask_pixels": 0,
        "retained_pixels": 0,
        "retained_fraction": float("nan"),
    }
    # Get mask dicom
    mask_path = RAW_IMG_ROOT / mask_rel
    if not mask_path.is_file():
        out["mask_status"] = "missing_mask"
        return out
    try:
        mask = read_dicom(mask_path)
    except Exception:
        out["mask_status"] = "unreadable_mask"
        return out

    # Get processed image dicom
    processed = read_dicom(PROCESSED_IMG_ROOT / image_rel)
    # Flag misatched image shapes between mask and image:
    # NOTE: These are silently let through by the cbis-ddsm-r pipeline by
    #   merging radiomics features of neighbouring abnormalities to
    #   abnormalities with mismatched mask-image pairs.
    if mask.shape != processed.shape:
        out["mask_status"] = "shape_mismatch"
        return out
    mask_pixels = int(np.count_nonzero(mask))
    # Flag empty masks
    if mask_pixels == 0:
        out["mask_status"] = "empty_mask"
        return out
    retained = int(np.count_nonzero((mask > 0) & (processed > 0)))
    out["mask_pixels"] = mask_pixels
    out["retained_pixels"] = retained
    out["retained_fraction"] = retained / mask_pixels
    return out


def run_audit(workers: int) -> pd.DataFrame:
    """Audit every row of the dataset CSV. Return a frame indexed by row id."""
    data = pd.read_csv(CBIS_DDSM_R_CSV_PATH, index_col="Unnamed: 0")
    jobs = [
        (int(row_id), str(image_rel), str(mask_rel))
        for row_id, image_rel, mask_rel in zip(
            data.index.tolist(),
            data["image_file_path"],
            data["ROI_mask_file_path"],
            strict=True,
        )
    ]
    logger.info(f"Auditing {len(jobs)} rows with {workers} workers")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results: list[dict[str, int | float | str]] = list(
            tqdm(
                pool.map(audit_row, jobs, chunksize=8),
                total=len(jobs),
                desc="Auditing rows",
            )
        )

    audit = pd.DataFrame(results).set_index("row_id")
    # Add useful metadata back in
    metadata_keep_cols = ["patient_id", "image_view", "abnormality_type", "pathology"]
    for col in metadata_keep_cols:
        audit[col] = data[col]
    return audit


def print_summary(audit: pd.DataFrame) -> None:
    """Log status counts, the retained-fraction distribution and breakdowns."""
    frac = audit["retained_fraction"]
    ok = audit["mask_status"] == "ok"
    buckets = {
        "== 1.0 (untouched)": frac == 1.0,
        "[0.999, 1.0)": (frac >= 0.999) & (frac < 1.0),
        "[0.5, 0.999)": (frac >= 0.5) & (frac < 0.999),
        "(0.0, 0.5)": (frac > 0.0) & (frac < 0.5),
        "== 0.0 (fully zeroed)": frac == 0.0,
    }
    affected = ok & (frac < 1.0)
    bad = affected | ~ok

    logger.info(f"Mask status:\n{audit['mask_status'].value_counts().to_string()}")
    logger.info(
        "Retained fraction:\n"
        + "\n".join(f"{k:>24}: {int((v & ok).sum())}" for k, v in buckets.items())
    )
    logger.info(f"Rows with any ROI/zeroed-pixel overlap: {int(affected.sum())}")
    logger.info(f"Rows excluded at threshold 1.0: {int(bad.sum())}")
    logger.info(
        "Affected rows by view/type:\n"
        + pd.crosstab(
            [audit.loc[bad, "abnormality_type"], audit.loc[bad, "image_view"]],
            audit.loc[bad, "pathology"],
            margins=True,
        ).to_string()
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Number of parallel DICOM-reading processes.",
    )
    args = parser.parse_args()

    # Make audit dataframe
    audit = run_audit(workers=args.workers)
    SAVED_DATA_PATH.mkdir(parents=True, exist_ok=True)
    # Save it
    audit.to_csv(ROI_RETENTION_AUDIT_PATH)
    logger.info(f"Per-row audit written to {ROI_RETENTION_AUDIT_PATH}")
    print_summary(audit)


if __name__ == "__main__":
    main()
