from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import OrderedDict
import polars as pl
import pandas as pd
from radiomics import featureextractor
from tqdm import tqdm


def extract_features(image_path: str, mask_path: str) -> OrderedDict[str, float]:
    extractor = featureextractor.RadiomicsFeatureExtractor()
    results: OrderedDict[str, float] = OrderedDict(
        extractor.execute(image_path, mask_path, label=255)
    )
    return results


def extract_all_features(
    combined_df: pl.DataFrame, workers: int
) -> pl.DataFrame | pd.DataFrame:
    lesions = list(zip(combined_df["full_mammo_path"], combined_df["path"]))

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(extract_features, image_path, mask_path): (
                image_path,
                mask_path,
            )
            for image_path, mask_path in lesions
        }
        for future in tqdm(as_completed(futures), total=len(futures)):
            image_path, mask_path = futures[future]
            result = future.result()
            result = OrderedDict(
                {
                    key: value
                    for key, value in result.items()
                    if key.startswith("original_")
                }
            )
            result["image_path"] = image_path
            result["mask_path"] = mask_path
            rows.append(dict(result))

    # try:
    #     features_df = pl.DataFrame(rows, infer_schema_length=None)
    # except Exception as e:
    #     print(e)
    #     print("Using pandas.")
    features_df = pd.DataFrame(rows)

    return features_df
