from consts.consts import RadiomicsConfig
from consts.paths import CBISDDSMRPaths, CBISDDSMPaths
from features.radiomics_features import RadiomicsFeatures
from loguru import logger

logger.remove()  # Remove the default stderr sink
logger.add("logs/radiomics.log", level="DEBUG", rotation="10 MB")


def main():
    # Paper for preprocessing guidance: https://pmc.ncbi.nlm.nih.gov/articles/PMC12559095/
    # No resampling based on pixel dimensions, since metadata is missing
    settings = {
        "label": int(RadiomicsConfig.LABEL),
        "force2D": bool(RadiomicsConfig.FORCE2D),
        "enableShape2D": True,
        # Discretize into a fixed number of gray-level bins (paper recommends 30-130);
        # replaces PyRadiomics' default binWidth=25, which gives only ~10 bins on the
        # 0-255 range that dicom_to_array already min-max normalizes each image to.
        "binCount": int(RadiomicsConfig.BIN_COUNT),
    }

    rf = RadiomicsFeatures(settings)

    rf.process_dataset(
        CBISDDSMPaths.CBIS_DDSM_RADIOMICS_CSV_PATH,
        CBISDDSMRPaths.CBIS_DDSM_R_RADIOMICS_FEATS_PATH,
    )


if __name__ == "__main__":
    main()
