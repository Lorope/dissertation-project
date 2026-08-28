import joblib
from argparse import ArgumentParser

import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
)

from dissertation_project.experiment.constants import (
    SAVED_MODELS_PATH,
    SAVED_RESULTS_PATH,
)
from dissertation_project.experiment.data import load_preprocessed_data


parser = ArgumentParser()

parser.add_argument(
    "model_save_name", type=str, help="Model save name (without '.joblib' suffix)."
)
parser.add_argument(
    "--no_rad",
    action="store_true",
    default=False,
    help="Don't use radiomics features.",
)

args = parser.parse_args()

pipe = joblib.load(
    (SAVED_MODELS_PATH / str(args.model_save_name)).with_suffix(".joblib")
)


data_dict = load_preprocessed_data()
y_pred = pipe.predict(data_dict["X_test"])
y_test = data_dict["y_test"]


print(f"accuracy           {accuracy_score(y_test, y_pred):.3f}")
print(f"balanced accuracy  {balanced_accuracy_score(y_test, y_pred):.3f}")
print()
print(classification_report(y_test, y_pred))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.savefig((SAVED_RESULTS_PATH / str(args.model_save_name)).with_suffix(".png"))
