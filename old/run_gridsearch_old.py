# from dissertation_project.pipeline import (
#     # make_aleph_pipeline,
# )
# import joblib
# import numpy as np
# import pandas as pd
# from sklearn.model_selection import (
#     GridSearchCV,
#     GroupShuffleSplit,
#     StratifiedGroupKFold,
# )
# import warnings

# warnings.filterwarnings(
#     "ignore",
#     message=".*force_all_finite.*",
#     category=FutureWarning,
# )

# data = pd.read_csv(
#     "cbis-ddsm-r/data/CBIS-DDSM-R/csv/cbis-ddsm-r-dataset.csv", index_col="Unnamed: 0"
# )

# # Temp: drop all calcifications/masses
# data = data[data["abnormality_type"] != "calcification"]
# data = data.dropna(axis=1, how="all")
# data = data.fillna("missing")

# # Two classes for Aleph (benign-without-callback counts as benign)
# data["pathology"] = data["pathology"].replace("BENIGN_WITHOUT_CALLBACK", "BENIGN")

# # Drop identifiers/paths that are not features
# data = data.drop(
#     columns=[
#         "abnormality_id",
#         "assessment",
#         "image_file_path",
#         "ROI_mask_file_path",
#         "cropped_image_file_path",
#     ]
# ).reset_index(drop=True)

# radiomics_cols = [c for c in data.columns if "original" in c]
# print(f"{data.shape[0]} lesions, {len(radiomics_cols)} radiomics features")
# data["pathology"].value_counts()

# X = data.drop(columns=["patient_id", "pathology"])
# y = data["pathology"]
# groups = data["patient_id"]

# splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=40)
# train_idx, test_idx = next(splitter.split(X, y, groups))

# X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
# y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# assert set(groups.iloc[train_idx]).isdisjoint(groups.iloc[test_idx])
# print(f"train {len(X_train)} lesions\ntest {len(X_test)} lesions")
# print("train:", y_train.value_counts().to_dict())
# print("test: ", y_test.value_counts().to_dict())


# # Do grid search CV on X_train


# categorical_variables = X.select_dtypes(exclude=np.number).columns.to_list()
# pipe = make_aleph_pipeline(
#     radiomics_cols=radiomics_cols,
#     bin_type="optbin",
#     aleph_params={
#         "minpos": 8,
#         "caching": "true",
#         "lazy_negs": "true",
#         "use_clinical": True,
#     },
#     optbin_params={
#         "categorical_variables": categorical_variables,
#         "max_n_bins": 5,
#     },
# )

# parameter_grid = {
#     "aleph__search": ["bf", "heuristic"],
#     "aleph__minacc": [0.65, 0.70],
#     "aleph__clauselength": [3, 5],
#     "aleph__evalfn": ["coverage", "laplace", "compression", "wracc", "auto_m"],
#     "aleph__noise": [3, 10, 30, 50],
# }

# cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)


# scoring = ["precision_macro", "recall_macro", "accuracy", "balanced_accuracy"]

# clf = GridSearchCV(
#     estimator=pipe,
#     param_grid=parameter_grid,
#     scoring=scoring,
#     cv=cv,
#     n_jobs=-1,
#     refit="balanced_accuracy",  # Refit the model on the whole dataset with best params according to this scoring (accuracy)
#     verbose=3,
# )

# clf.fit(X_train, y_train, groups=groups.iloc[train_idx])

# # Save
# joblib.dump(clf, "fitted_aleph_noise_variation_2.joblib")
