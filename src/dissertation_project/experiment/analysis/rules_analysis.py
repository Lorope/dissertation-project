"""Do analysis of rules for aleph, pygol, and rulefit."""

from argparse import ArgumentParser

import joblib
import pandas as pd

from dissertation_project.experiment.constants import SAVED_MODELS_PATH
from dissertation_project.experiment.data import load_preprocessed_data

parser = ArgumentParser()

parser.add_argument(
    "model_save_name", type=str, help="Model save name (without '.joblib' suffix)."
)
parser.add_argument(
    "--train",
    action="store_true",
    default=False,
    help="Report coverage over the training set instead of the holdout.",
)


def main() -> None:
    args = parser.parse_args()

    gs = joblib.load(
        (SAVED_MODELS_PATH / str(args.model_save_name)).with_suffix(".joblib")
    )
    pipe = gs.best_estimator_
    clf = pipe[-1]

    data_dict = load_preprocessed_data()
    split = "train" if args.train else "test"
    X, y = data_dict[f"X_{split}"], data_dict[f"y_{split}"]

    # The classifier sees the transformed frame, so coverage is asked of that
    # rather than of the raw features.
    summary = clf.rule_coverage(pipe[:-1].transform(X), y)

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.drop(columns="clause"))
        print()
    for rule, clause in zip(summary["rule"], summary["clause"]):
        print(f"{rule}. {clause}")

    print()
    print(f"examples          {summary.attrs['n_examples']}")
    print(f"positives         {summary.attrs['n_pos']}")
    print(f"covered by theory {summary.attrs['theory_covered']}")
    print(f"  of which pos    {summary.attrs['theory_pos_covered']}")


# The ILP classifiers spawn worker processes, which re-import this module.
if __name__ == "__main__":
    main()
