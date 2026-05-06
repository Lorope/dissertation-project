import polars as pl
from pathlib import Path
from tqdm import tqdm
import pydicom
import re
import matplotlib.pyplot as plt


def main() -> None:
    from dissertation_project.loading import load_combined_data

    root = Path("data/CBIS-DDSM")

    combined_df = load_combined_data(root)

    # from dissertation_project.radiomics import extract_all_features

    # features_df = extract_all_features(combined_df, None)
    # features_df.to_csv("features.csv")

    input_radiomics_csv: pl.DataFrame = combined_df.select(["full_mammo_path", "path"])
    input_radiomics_csv = input_radiomics_csv.rename({"full_mammo_path": "Image", "path": "Mask"})
    input_radiomics_csv = input_radiomics_csv.slice(0, 11)
    input_radiomics_csv.write_csv("input_radiomics_2.csv")



if __name__ == "__main__":
    main()
