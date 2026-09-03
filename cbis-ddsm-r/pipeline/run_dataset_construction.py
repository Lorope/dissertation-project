import pandas as pd
from consts.consts import FeatureNames
from consts.paths import CBISDDSMPaths, CBISDDSMRPaths


def main():
    metadata = pd.read_csv(CBISDDSMPaths.CBIS_DDSM_DATASET_CSV_PATH)
    radiomics_data = pd.read_csv(CBISDDSMRPaths.CBIS_DDSM_R_RADIOMICS_FEATS_PATH)
    radiomics_data = radiomics_data.loc[
        :, ~radiomics_data.columns.str.contains("^Unnamed")
    ]

    # Join on the lesion, not on image_file_path to avoid collapsing
    # multi-lesion images to a single row.
    metadata = metadata.drop(columns=[FeatureNames.ROI_FILE_PATH])
    full_dataset = pd.merge(
        metadata,
        radiomics_data.drop(columns=[FeatureNames.IMG_FILE_PATH]),
        on=FeatureNames.LESION_ID,
        how="inner",
        validate="one_to_one",
    )
    full_dataset = full_dataset.loc[:, ~full_dataset.columns.str.contains("^Unnamed")]
    full_dataset.to_csv(CBISDDSMRPaths.CBIS_DDSM_R_DATASET_PATH)


if __name__ == "__main__":
    main()
