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

from dissertation_project.experiment.roi_audit import read_dicom
from dissertation_project.experiment.constants import (
    CBIS_DDSM_R_CSV_PATH,
    METADATA_COLS,
    PROCESSED_IMG_ROOT,
    RAW_IMG_ROOT,
    ROI_RETENTION_AUDIT_PATH,
    SAVED_EXAMPLES_PATH,
    SAVED_MODELS_PATH,
)
from dissertation_project.experiment.data import load_preprocessed_data
from dissertation_project.models import RuleFitDataFrameClassifier
from dissertation_project.pipeline import MODELS
from dissertation_project.rules import RuleCoverageMixin

PANEL_CHOICES = ("raw", "processed", "mask", "overlay")


def _panel_suffix(panels: tuple[str, ...]) -> str:
    """
    First letter of each selected panel, in canonical order — a compact
    filename tag so re-runs with different panel sets don't overwrite.
    """
    selected = set(panels)
    return "".join(p[0] for p in PANEL_CHOICES if p in selected)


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
    panels: tuple[str, ...] = PANEL_CHOICES,
) -> None:
    """
    Any subset of: raw mammogram, the processed image the radiomics were
    computed on, the ROI mask, and the mask outlined on the processed image.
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

    panel_specs = {
        "raw": ("Mammogram", small_raw, False),
        "processed": ("Processed (model input)", small_processed, False),
        "mask": ("ROI mask", small_mask, False),
        "overlay": ("Overlay", small_processed, True),
    }
    fig, axes = plt.subplots(
        1, len(panels), figsize=(3.5 * len(panels), 5), squeeze=False
    )
    for ax, key in zip(axes[0], panels):
        title, image, draw_contours = panel_specs[key]
        ax.set_title(title)
        ax.set_axis_off()
        ax.imshow(image, cmap="gray")
        if draw_contours:
            for contour in contours:
                points = contour.squeeze(axis=1)
                # Close the outline back to its starting point
                points = np.vstack([points, points[:1]])
                ax.plot(points[:, 0], points[:, 1], color="red", linewidth=1.2)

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


def _write_panels(
    meta: pd.Series,
    panels: tuple[str, ...],
    out_dir: Path,
    stem: str,
    header: list[str],
) -> None:
    """Draw the image panels for one dataset row and write the report beside them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = _panel_suffix(panels)
    figure_path = out_dir / f"{stem}_{suffix}.png"
    raw = read_dicom(RAW_IMG_ROOT / str(meta["image_file_path"]))
    processed = read_dicom(PROCESSED_IMG_ROOT / str(meta["image_file_path"]))
    mask = read_dicom(RAW_IMG_ROOT / str(meta["ROI_mask_file_path"]))
    save_case_figure(raw, processed, mask, meta, figure_path, panels=panels)

    report = [
        *header,
        "",
        *(f"{col:<20}{meta[col]}" for col in METADATA_COLS),
        "",
        f"Figure written to {figure_path}",
    ]
    text = "\n".join(report)
    print(text)
    report_path = out_dir / f"{stem}_{suffix}.txt"
    report_path.write_text(text + "\n")
    print(f"Report written to {report_path}")


def _zeroed_row_ids() -> list[int]:
    """Dataset row ids where preprocessing fully zeroed the lesion ROI."""
    if not ROI_RETENTION_AUDIT_PATH.is_file():
        raise SystemExit(
            f"{ROI_RETENTION_AUDIT_PATH} not found. Run `roi_audit` first."
        )
    audit = pd.read_csv(ROI_RETENTION_AUDIT_PATH, index_col="row_id")
    zeroed = audit.index[
        (audit["mask_status"] == "ok") & (audit["retained_fraction"] == 0.0)
    ]
    return [int(i) for i in zeroed]


def explain_zeroed_example(
    position: int, panels: tuple[str, ...], out_dir: Path
) -> None:
    """
    Render a lesion whose ROI was fully zeroed by preprocessing.

    These rows are dropped by `data.py` before the train/test split, so no
    model prediction is possible — this only writes the image panels and
    the audit context.
    """
    row_ids = _zeroed_row_ids()
    if not row_ids:
        raise SystemExit("No fully zeroed rows found in the ROI audit.")
    if not 0 <= position < len(row_ids):
        raise SystemExit(
            f"position must be in [0, {len(row_ids) - 1}] "
            f"({len(row_ids)} zeroed rows), got {position}"
        )

    label = row_ids[position]
    csv = pd.read_csv(CBIS_DDSM_R_CSV_PATH, index_col="Unnamed: 0")
    meta: pd.Series = csv.loc[label]  # type: ignore[assignment]

    _write_panels(
        meta,
        panels,
        out_dir,
        f"zeroed_{label}",
        [
            f"Zeroed-ROI example {position} of {len(row_ids)} (dataset row {label})",
            "The lesion ROI was fully erased by preprocessing; row excluded from"
            " training/eval.",
        ],
    )


def explain_row(row_id: int, panels: tuple[str, ...], out_dir: Path) -> None:
    csv = pd.read_csv(CBIS_DDSM_R_CSV_PATH, index_col="Unnamed: 0")
    if row_id not in csv.index:
        raise SystemExit(f"no row {row_id} in {CBIS_DDSM_R_CSV_PATH}")
    meta: pd.Series = csv.loc[row_id]  # type: ignore[assignment]
    _write_panels(meta, panels, out_dir, f"row_{row_id}", [f"Dataset row {row_id}"])


def explain_example(
    position: int,
    feature_set: str,
    models: list[str],
    out_dir: Path,
    panels: tuple[str, ...] = PANEL_CHOICES,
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
    suffix = _panel_suffix(panels)
    figure_path = out_dir / f"example_{label}_{suffix}.png"
    raw = read_dicom(RAW_IMG_ROOT / str(meta["image_file_path"]))
    processed = read_dicom(PROCESSED_IMG_ROOT / str(meta["image_file_path"]))
    mask = read_dicom(RAW_IMG_ROOT / str(meta["ROI_mask_file_path"]))
    save_case_figure(raw, processed, mask, meta, figure_path, panels=panels)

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
    report_path = out_dir / f"example_{label}_{suffix}.txt"
    report_path.write_text(text + "\n")
    print(f"Report written to {report_path}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "position",
        type=int,
        nargs="?",
        default=0,
        help=(
            "Position of the example in the holdout set (0-based). "
            "With --zeroed, indexes into the list of fully zeroed rows instead."
        ),
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        default="cli_rad",
        choices=["cli_rad", "cli", "rad"],
        help="Which fitted feature-set variant of each model to query.",
    )
    parser.add_argument(
        "--panels",
        nargs="+",
        choices=PANEL_CHOICES,
        default=list(PANEL_CHOICES),
        help="Which image panels to draw (default: all four).",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--zeroed",
        action="store_true",
        help=(
            "Render an example whose ROI was fully zeroed by preprocessing "
            "(excluded from training/eval; no model predictions are shown)."
        ),
    )
    selection.add_argument(
        "--row",
        type=int,
        help=(
            "Render one dataset row by its CSV row id instead of by holdout "
            "position. Reaches rows excluded from the split; panels only, no "
            "model predictions."
        ),
    )
    args = parser.parse_args()
    panels = tuple(args.panels)
    if args.row is not None:
        explain_row(args.row, panels, SAVED_EXAMPLES_PATH)
    elif args.zeroed:
        explain_zeroed_example(args.position, panels, SAVED_EXAMPLES_PATH)
    else:
        explain_example(
            args.position, args.feature_set, list(MODELS), SAVED_EXAMPLES_PATH, panels
        )


if __name__ == "__main__":
    main()
