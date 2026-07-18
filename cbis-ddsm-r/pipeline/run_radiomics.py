from consts.consts import RadiomicsConfig
from consts.paths import CBISDDSMRPaths, CBISDDSMPaths
from features.radiomics_features import RadiomicsFeatures
from loguru import logger

logger.remove()  # Remove the default stderr sink
logger.add("logs/radiomics.log", level="DEBUG", rotation="10 MB")


def main():
    settings = {
        "label": int(RadiomicsConfig.LABEL),
        "force2D": bool(RadiomicsConfig.FORCE2D),
        "enableShape2D": True,
    }

    rf = RadiomicsFeatures(settings)

    rf.process_dataset(
        CBISDDSMPaths.CBIS_DDSM_RADIOMICS_CSV_PATH,
        CBISDDSMRPaths.CBIS_DDSM_R_RADIOMICS_FEATS_PATH,
    )


if __name__ == "__main__":
    main()
