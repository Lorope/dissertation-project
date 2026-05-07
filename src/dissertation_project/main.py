import polars as pl
from pathlib import Path


def main() -> None:
    from dissertation_project.loading import load_combined_data

    root = Path("data/CBIS-DDSM")

    combined_df = load_combined_data(root)

    # from dissertation_project.radiomics import extract_all_features

    # features_df = extract_all_features(combined_df, None)
    # features_df.to_csv("features.csv")

    input_radiomics_csv: pl.DataFrame = combined_df.select(["full_mammo_path", "path"])
    input_radiomics_csv = input_radiomics_csv.rename(
        {"full_mammo_path": "Image", "path": "Mask"}
    )
    # input_radiomics_csv = input_radiomics_csv.slice(0, 11)

    df_size = input_radiomics_csv.height
    df_size = 3013
    n_smaller_dfs = 10
    increment = int(df_size / n_smaller_dfs)
    for i in range(n_smaller_dfs):
        start = i * increment
        if i == n_smaller_dfs - 1:
            stop = df_size
        else:
            stop = ((i + 1) * increment) - 1
        small_input_radiomics_csv = input_radiomics_csv.slice(start, stop)

        small_input_radiomics_csv.write_csv(f"{i}_small_input_radiomics.csv")


if __name__ == "__main__":
    main()
