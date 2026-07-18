# import os
# from loguru import logger
# from storage.local import LocalHandler
# from consts.paths import CBISDDSMPaths, CBISDDSMRPaths
# from preprocessing.image_processing import ImageProcessor
# from consts.consts import FeatureNames, SuccessLogMessages, ImgProcessingConfig, WarningLogMessages


# def main() -> None:
#     handler = LocalHandler()
#     not_found_paths = []

#     logger.info(SuccessLogMessages.MSG_FULL_MMG_DCM)
#     logger.info(SuccessLogMessages.MSG_DICOM_INFO)

#     full_data = handler.read_csv(CBISDDSMPaths.CBIS_DDSM_DATASET_CSV_PATH)

#     for _, row in full_data.iterrows():
#         dicom_file = str(row[FeatureNames.IMG_FILE_PATH])
#         laterality = str(row[FeatureNames.BREAST_LATERALITY])
#         view = str(row[FeatureNames.IMAGE_VIEW])

#         original_file = os.path.join(CBISDDSMPaths.CBIS_DDSM_IMG_PATH, dicom_file)
#         processed_file = os.path.join(CBISDDSMRPaths.CBIS_DDSM_R_IMG_PATH, dicom_file)

#         try:
#             dicom_img = handler.read_dicom(original_file)

#             ImageProcessor().process(
#                 handler=handler,
#                 processed_img_path=processed_file,
#                 laterality=laterality,
#                 view=view,
#                 dcm_img=dicom_img,
#                 blur_kernel=int(ImgProcessingConfig.BLUR_KERNEL),
#                 thresh=int(ImgProcessingConfig.THRESHOLD),
#                 thresh_max_value=int(ImgProcessingConfig.THRESH_BINARY_MAXVAL),
#                 obj_kernel=int(ImgProcessingConfig.OBJECT_KERNEL),
#                 obj_lab_value=int(ImgProcessingConfig.LABEL_VALUE),
#             )

#         except Exception as e:
#             logger.warning(f"{WarningLogMessages.SKIPPING_IMG_MSG} {original_file}: {e}")
#             not_found_paths.append(original_file)

#     if not_found_paths:
#         logger.info(f"{len(not_found_paths)} {WarningLogMessages.NOT_PROCESSED_IMG_MSG}")
#         for path in not_found_paths:
#             logger.info(f" - {path}")
#     else:
#         logger.success(SuccessLogMessages.PREPROCESS_IMG_MSG)


# if __name__ == "__main__":
#     main()


import os
from loguru import logger
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from storage.local import LocalHandler
from consts.paths import CBISDDSMPaths, CBISDDSMRPaths
from preprocessing.image_processing import ImageProcessor
from consts.consts import (
    FeatureNames,
    SuccessLogMessages,
    ImgProcessingConfig,
    WarningLogMessages,
)
from typing import Optional, Any
from collections.abc import Hashable
import pandas as pd


logger.remove()  # Remove the default stderr sink
logger.add("logs/improc.log", level="DEBUG", rotation="10 MB")


def process_row(row_tuple: tuple[Hashable, pd.Series[Any]]) -> Optional[str]:
    """Returns (failed_path, stats_dict). failed_path is None on success; stats_dict is None on error."""
    _, row = row_tuple
    handler = LocalHandler()

    dicom_file = str(row[FeatureNames.IMG_FILE_PATH])
    laterality = str(row[FeatureNames.BREAST_LATERALITY])
    view = str(row[FeatureNames.IMAGE_VIEW])
    original_file = os.path.join(CBISDDSMPaths.CBIS_DDSM_IMG_PATH, dicom_file)
    processed_file = os.path.join(CBISDDSMRPaths.CBIS_DDSM_R_IMG_PATH, dicom_file)

    try:
        dicom_img = handler.read_dicom(original_file)
        ImageProcessor().process(
            handler=handler,
            processed_img_path=processed_file,
            laterality=laterality,
            view=view,
            dcm_img=dicom_img,
            blur_kernel=int(ImgProcessingConfig.BLUR_KERNEL),
            thresh=int(ImgProcessingConfig.THRESHOLD),
            thresh_max_value=int(ImgProcessingConfig.THRESH_BINARY_MAXVAL),
            obj_kernel=int(ImgProcessingConfig.OBJECT_KERNEL),
            obj_lab_value=int(ImgProcessingConfig.LABEL_VALUE),
        )
        return None
    except Exception as e:
        logger.warning(f"{WarningLogMessages.SKIPPING_IMG_MSG} {original_file}: {e}")
        return original_file


def main() -> None:
    handler = LocalHandler()
    logger.info(SuccessLogMessages.MSG_FULL_MMG_DCM)
    logger.info(SuccessLogMessages.MSG_DICOM_INFO)

    full_data = handler.read_csv(CBISDDSMPaths.CBIS_DDSM_DATASET_CSV_PATH)
    rows = list(full_data.iterrows())

    not_found_paths = []

    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(process_row, row): row for row in rows}

        with tqdm(total=len(rows), desc="Processing images") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result:
                    not_found_paths.append(result)
                pbar.update(1)

    if not_found_paths:
        logger.info(
            f"{len(not_found_paths)} {WarningLogMessages.NOT_PROCESSED_IMG_MSG}"
        )
        for path in not_found_paths:
            logger.info(f" - {path}")
    else:
        logger.success(SuccessLogMessages.PREPROCESS_IMG_MSG)


if __name__ == "__main__":
    main()
