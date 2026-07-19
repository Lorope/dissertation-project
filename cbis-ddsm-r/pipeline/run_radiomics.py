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
        # Use fixed bin width instead of bin umber as per PyRadiomics recommendation for reproducibility.
        # Makes even more sense since the image is normalised over 0-255 in dicom_to_array().
        # binWidth=4 gives ~64 bins over that range.
        # That's within the 30-130 the paper recommends, and finer than PyRadiomics'
        # default binWidth=25 (~10 bins).
        "binWidth": int(RadiomicsConfig.BIN_WIDTH),
    }

    rf = RadiomicsFeatures(settings)

    rf.process_dataset(
        CBISDDSMPaths.CBIS_DDSM_RADIOMICS_CSV_PATH,
        CBISDDSMRPaths.CBIS_DDSM_R_RADIOMICS_FEATS_PATH,
    )


if __name__ == "__main__":
    main()
