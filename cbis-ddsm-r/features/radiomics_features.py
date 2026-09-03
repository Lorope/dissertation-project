# import os
# import numpy as np
# import pandas as pd
# from tqdm import tqdm
# import SimpleITK as sitk
# from loguru import logger
# from radiomics import featureextractor
# from storage.local import LocalHandler
# from preprocessing.image_utils import dicom_to_array
# from consts.paths import CBISDDSMRPaths, CBISDDSMPaths
# from consts.consts import RadiomicsFeatureNames, FeatureNames


# class RadiomicsFeatures:
#     def __init__(self, settings: dict):
#         self.handler = LocalHandler()
#         self.settings = settings
#         self.feature_extractor = featureextractor.RadiomicsFeatureExtractor(**settings)

#     def extract_features(self, image_array: np.ndarray, label_array: np.ndarray) -> dict:
#         image = sitk.GetImageFromArray(image_array)
#         label = sitk.GetImageFromArray(label_array)
#         label.CopyInformation(image)
#         result = self.feature_extractor.execute(image, label)

#         clean_result = {
#             k: v for k, v in result.items()
#             if not (k.startswith("diagnostics") or k.startswith("general"))
#         }

#         return clean_result

#     def process_dataset(self, dataset_path: str, output_file: str) -> None:
#         dataset = pd.read_csv(dataset_path)
#         all_results = []

#         for index, row in tqdm(dataset.iterrows(), total=dataset.shape[0]):
#             image_id = str(row[RadiomicsFeatureNames.IMAGE])
#             mask_id = str(row[RadiomicsFeatureNames.MASK])

#             image_path = os.path.join(CBISDDSMRPaths.CBIS_DDSM_R_IMG_PATH, image_id)
#             mask_path = os.path.join(CBISDDSMPaths.CBIS_DDSM_IMG_PATH, mask_id)

#             try:
#                 image_dcm = self.handler.read_dicom(image_path)
#                 label_dcm = self.handler.read_dicom(mask_path)

#                 image_array = dicom_to_array(image_dcm)
#                 label_array = dicom_to_array(label_dcm)

#                 result = self.extract_features(image_array, label_array)
#                 result[FeatureNames.IMG_FILE_PATH] = image_id

#                 all_results.append(result)

#             except Exception as e:
#                 logger.error(f"Error processing image {image_id}: {str(e)}")

#         results_df = pd.DataFrame(all_results)
#         self.handler.save_csv(dataset_path, output_file, results_df)


import os
import glob
import pandas as pd
import pydicom
from tqdm import tqdm
import SimpleITK as sitk
from loguru import logger
from radiomics import featureextractor
from concurrent.futures import ProcessPoolExecutor, as_completed
from storage.local import LocalHandler
from preprocessing.image_utils import dicom_to_array
from consts.paths import CBISDDSMRPaths, CBISDDSMPaths
from consts.consts import RadiomicsFeatureNames, FeatureNames

_extractor: featureextractor.RadiomicsFeatureExtractor | None = None


def _init_worker(settings: dict) -> None:
    global _extractor
    _extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    _extractor.enableFeatureClassByName("shape2D")


def _dicom_shape(path: str) -> tuple:
    """(rows, columns) of a DICOM, read from the header only."""
    dataset = pydicom.dcmread(path, stop_before_pixels=True)
    return (int(dataset.Rows), int(dataset.Columns))


def _resolve_mask_path(mask_id: str, image_path: str) -> str | None:
    """
    Return the file in the lesion's ROI series that is the full-size mask.

    The order of the mask and the cropped image are not consistent.
    """
    series_dir = os.path.join(
        CBISDDSMPaths.CBIS_DDSM_IMG_PATH, os.path.dirname(mask_id)
    )
    want = _dicom_shape(image_path)
    for candidate in sorted(glob.glob(os.path.join(series_dir, "*.dcm"))):
        try:
            if _dicom_shape(candidate) == want:
                return candidate
        except Exception:
            continue
    return None


def _process_row(args: tuple) -> tuple[int, dict] | None:
    index, row = args

    image_id = str(row[RadiomicsFeatureNames.IMAGE])
    mask_id = str(row[RadiomicsFeatureNames.MASK])
    image_path = os.path.join(CBISDDSMRPaths.CBIS_DDSM_R_IMG_PATH, image_id)

    try:
        mask_path = _resolve_mask_path(mask_id, image_path)
        if mask_path is None:
            logger.error(f"No full-size mask in ROI series for {mask_id}")
            return None

        handler = LocalHandler()
        image_dcm = handler.read_dicom(image_path)
        label_dcm = handler.read_dicom(mask_path)
        image_array = dicom_to_array(image_dcm)
        label_array = dicom_to_array(label_dcm)

        image = sitk.GetImageFromArray(image_array)
        label = sitk.GetImageFromArray(label_array)
        label.CopyInformation(image)

        result = _extractor.execute(image, label)
        clean_result = {
            k: v
            for k, v in result.items()
            if not (k.startswith("diagnostics") or k.startswith("general"))
        }
        clean_result[FeatureNames.IMG_FILE_PATH] = image_id
        # Tie features to lesion not mammo and record mask for later use
        clean_result[FeatureNames.LESION_ID] = row[FeatureNames.LESION_ID]
        clean_result[FeatureNames.ROI_FILE_PATH] = os.path.relpath(
            mask_path, CBISDDSMPaths.CBIS_DDSM_IMG_PATH
        )
        return (index, clean_result)

    except Exception as e:
        logger.error(f"Error processing image {image_id}: {str(e)}")
        return None


class RadiomicsFeatures:
    def __init__(self, settings: dict):
        self.handler = LocalHandler()
        self.settings = settings

    def process_dataset(self, dataset_path: str, output_file: str) -> None:
        dataset = pd.read_csv(dataset_path)
        args = [(i, row) for i, (_, row) in enumerate(dataset.iterrows())]
        all_results = []

        with ProcessPoolExecutor(
            initializer=_init_worker, initargs=(self.settings,)
        ) as executor:
            futures = {executor.submit(_process_row, arg): arg for arg in args}

            with tqdm(total=len(args), desc="Extracting radiomics features") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    if result is not None:
                        all_results.append(result)
                    pbar.update(1)

        all_results.sort(key=lambda x: x[0])
        results_df = pd.DataFrame([r for _, r in all_results])
        self.handler.save_csv(dataset_path, output_file, results_df)
