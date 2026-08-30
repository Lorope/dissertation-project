"""
Explain a single test-set example end to end.

Given a position in the test set, it makes a plot containing the mammograms
(raw and processed), the lesion mask, and the lesion mask outline overlayed
on the processed mammo.

Also reports the rules that fired for that example (Aleph, PyGol, RuleFit)
"""

from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import pydicom.uid

from dissertation_project.experiment.constants import (
    CBIS_DDSM_R_CSV_PATH,
    METADATA_COLS,
    PROCESSED_IMG_ROOT,
    RAW_IMG_ROOT,
    SAVED_EXAMPLES_PATH,
    SAVED_MODELS_PATH,
)
from dissertation_project.experiment.data import load_preprocessed_data
from dissertation_project.models import RuleFitDataFrameClassifier
from dissertation_project.pipeline import MODELS
from dissertation_project.rules import RuleCoverageMixin


def read_dicom(path: Path) -> np.ndarray:
    """Read a CBIS-DDSM DICOM as a 2D array."""
    dataset = pydicom.dcmread(path)
    # Lifted transfer syntax correction from `cbis-ddsm-r/preprocessing/image_utils.py`
    dataset.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
    image = np.asarray(dataset.pixel_array)
    if image.ndim > 2:
        image = image[:, :, 0]
    return image


def _shrink(image: np.ndarray, interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    # Downsample large dicom images
    downsample_factor = 4
    return cv2.resize(
        image,
        (image.shape[1] // downsample_factor, image.shape[0] // downsample_factor),
        interpolation=interpolation,
    )


def save_case_figure(
    raw: np.ndarray,
    processed: np.ndarray,
    mask: np.ndarray,
    meta: pd.Series,
    save_path: Path,
) -> None:
    """
    Raw mammogram, the processed image the radiomics were computed on, the ROI
    mask, and the mask outlined on the processed image.
    """
    if mask.shape != raw.shape:
        mask = cv2.resize(mask, (raw.shape[1], raw.shape[0]))
    small_raw = _shrink(raw)
    small_processed = _shrink(processed)
    small_mask = cv2.resize(
        mask, (small_raw.shape[1], small_raw.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    binary = (small_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    fig, axes = plt.subplots(1, 4, figsize=(14, 5))
    titles = ("Mammogram", "Processed (model input)", "ROI mask", "Overlay")
    for ax, title in zip(axes, titles):
        ax.set_title(title)
        ax.set_axis_off()
    axes[0].imshow(small_raw, cmap="gray")
    axes[1].imshow(small_processed, cmap="gray")
    axes[2].imshow(small_mask, cmap="gray")
    axes[3].imshow(small_processed, cmap="gray")
    for contour in contours:
        points = contour.squeeze(axis=1)
        # Close the outline back to its starting point
        points = np.vstack([points, points[:1]])
        axes[3].plot(points[:, 0], points[:, 1], color="red", linewidth=1.2)

    fig.suptitle(
        f"{meta['patient_id']} {meta['breast_laterality']} {meta['image_view']} "
        f"(abnormality {meta['abnormality_id']}) — {meta['pathology']}"
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def rulefit_fired_rules(
    clf: RuleFitDataFrameClassifier, transformed: pd.DataFrame
) -> pd.DataFrame:
    """
    Every RuleFit rule with whether it fired on the (single) given example.

    RuleFit's fitted coefficient vector is [linear terms..., rule terms...] and
    its rule lists are aligned with the rule block, so the table is built
    directly from those rather than via `get_rules` (which interleaves rows).
    """
    model = clf.model_
    n_linear = len(model.coef) - len(model.rules_)
    # transform() queries the placeholder (X_0, X_1, ...) form of each rule
    # against positional columns, so the frame must be in fit-time order.
    placeholder_rules = [str(rule) for rule in model.rules_without_feature_names_]
    aligned = transformed[clf.feature_names_in_].to_numpy()
    fired = model.transform(aligned, placeholder_rules)[0].astype(bool)
    return pd.DataFrame(
        {
            "rule": [rule.rule for rule in model.rules_],
            "coef": np.asarray(model.coef[n_linear:], dtype=float),
            "support": [rule.support for rule in model.rules_],
            "fired": fired,
        }
    )


def rulefit_report(
    clf: RuleFitDataFrameClassifier, transformed: pd.DataFrame
) -> list[str]:
    """Report lines: the fired rules and how they add up to the prediction."""
    rules = rulefit_fired_rules(clf, transformed)
    fired = rules[rules["fired"] & (rules["coef"] != 0)].reindex(
        rules[rules["fired"] & (rules["coef"] != 0)]["coef"]
        .abs()
        .sort_values(ascending=False)
        .index
    )
    n_active = int((rules["coef"] != 0).sum())
    toward_pos, toward_neg = clf.classes_[1], clf.classes_[0]

    lines = [
        f"Fired rules ({len(fired)} of {n_active} with nonzero coefficient; "
        + f"positive coefficients push toward {toward_pos}, negative toward {toward_neg}):"
    ]
    for row in fired.itertuples():
        lines.append(f"  [{row.coef:+.3f}] {row.rule}")

    intercept = float(np.ravel(clf.model_.intercept)[0])
    rule_sum = float(fired["coef"].sum())
    total = rule_sum + intercept
    lines.append(
        f"Score: {rule_sum:+.3f} (rules) {intercept:+.3f} (intercept) "
        f"= {total:+.3f} -> {toward_pos if total > 0.5 else toward_neg}"
    )
    return lines


def ilp_report(
    clf: RuleCoverageMixin, transformed: pd.DataFrame, prediction: str
) -> list[str]:
    """Report lines: the theory clauses covering the example."""
    fired = clf.explain(transformed).iloc[0]
    n_rules = len(clf.get_theory())
    if not fired:
        return [
            f"No rule of the {n_rules}-clause theory covered this example, "
            + f"so it defaults to {prediction}."
        ]
    lines = [f"Fired rules ({len(fired)} of {n_rules}):"]
    lines += [f"  {clause}" for clause in fired]
    return lines


def explain_example(
    position: int, feature_set: str, models: list[str], out_dir: Path
) -> None:
    data = load_preprocessed_data()
    X_test: pd.DataFrame = data["X_test"]  # type: ignore[assignment]
    y_test: pd.Series = data["y_test"]  # type: ignore[assignment]
    # Sanity check selected position
    if not 0 <= position < len(X_test):
        raise SystemExit(f"position must be in [0, {len(X_test) - 1}], got {position}")

    row = X_test.iloc[[position]]
    truth = str(y_test.iloc[position])
    # Use the saved dataframes because they keep the original CSV's index,
    # which allows joining and retrieving metadata.
    label = row.index[0]
    csv = pd.read_csv(CBIS_DDSM_R_CSV_PATH, index_col="Unnamed: 0")
    meta = csv.loc[label]

    out_dir.mkdir(parents=True, exist_ok=True)
    figure_path = out_dir / f"example_{label}.png"
    raw = read_dicom(RAW_IMG_ROOT / str(meta["image_file_path"]))
    processed = read_dicom(PROCESSED_IMG_ROOT / str(meta["image_file_path"]))
    mask = read_dicom(RAW_IMG_ROOT / str(meta["ROI_mask_file_path"]))
    save_case_figure(raw, processed, mask, meta, figure_path)

    report = [
        f"Holdout example {position} (dataset row {label})",
        "",
        *(f"{col:<20}{meta[col]}" for col in METADATA_COLS),
        "",
        f"Figure written to {figure_path}",
        "",
    ]

    predictions: dict[str, str] = {}
    rule_sections: list[str] = []
    for model in models:
        path = SAVED_MODELS_PATH / f"fitted_{model}_{feature_set}.joblib"
        if not path.is_file():
            print(f"WARNING: no fitted model at {path}; skipping {model}.")
            continue
        searcher = joblib.load(path)
        pipe = searcher.best_estimator_
        prediction = str(pipe.predict(row)[0])
        predictions[model] = prediction

        clf: Any = pipe[-1]
        if not isinstance(clf, (RuleCoverageMixin, RuleFitDataFrameClassifier)):
            continue
        transformed = pipe[:-1].transform(row)
        if isinstance(clf, RuleFitDataFrameClassifier):
            lines = rulefit_report(clf, transformed)
        else:
            lines = ilp_report(clf, transformed, prediction)
        rule_sections += [f"== {model} ==", *lines, ""]

    report.append(f"{'model':<15}{'prediction':<12}(truth: {truth})")
    for model, prediction in predictions.items():
        mark = "correct" if prediction == truth else "WRONG"
        report.append(f"{model:<15}{prediction:<12}{mark}")
    report += ["", *rule_sections]

    text = "\n".join(report)
    print(text)
    report_path = out_dir / f"example_{label}.txt"
    report_path.write_text(text + "\n")
    print(f"Report written to {report_path}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "position",
        type=int,
        nargs="?",
        default=0,
        help="Position of the example in the holdout set (0-based).",
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="cli_rad",
        choices=["cli_rad", "cli", "rad"],
        help="Which fitted feature-set variant of each model to query.",
    )
    args = parser.parse_args()
    explain_example(args.position, args.feature_set, list(MODELS), SAVED_EXAMPLES_PATH)


if __name__ == "__main__":
    main()
