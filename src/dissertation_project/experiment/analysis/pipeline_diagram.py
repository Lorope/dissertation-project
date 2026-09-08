"""
Draw scikit-learn's HTML representation of the fitted pipelines.

Writes one self-contained HTML file per pipeline and, when Firefox is installed,
renders each to a cropped PNG through Firefox's headless screenshot mode. The
figures show which steps each estimator receives.
"""

import re
import subprocess
import tempfile
import time
from argparse import ArgumentParser
from pathlib import Path

import joblib
from PIL import Image, ImageChops
from sklearn.model_selection import GridSearchCV
from sklearn.utils import estimator_html_repr

from dissertation_project.experiment.constants import (
    SAVED_MODELS_PATH,
    SAVED_RESULTS_PATH,
)

# Fitted pipelines drawn by default: an ILP pipeline, the longest baseline
# pipeline (one-hot and scaling), and a clinical-only pipeline with no filters.
DEFAULT_MODELS = ("fitted_aleph_cli_rad", "fitted_svc_cli_rad", "fitted_aleph_cli")

FIREFOX = Path("/Applications/Firefox.app/Contents/MacOS/firefox")
# Headless Firefox captures one pixel per CSS pixel whatever the DPI settings
# say, so the resolution of the figure is set by zooming the page instead.
ZOOM = 3
# Width only: the capture then spans the full height of the page.
WINDOW_WIDTH = 1600
CROP_MARGIN = 12
# Seconds to wait for the PNG after Firefox exits.
SCREENSHOT_WAIT = 15

# Only stock scikit-learn steps carry a documentation-link badge. Dropping it
# makes the project's own steps and the library's look alike.
DOC_LINK = re.compile(r'<a class="sk-estimator-doc-link[^"]*"[^>]*>.*?</a>', re.DOTALL)

# Throwaway profile: light colour scheme and no first-run chrome.
USER_PREFS = """\
user_pref("ui.systemUsesDarkTheme", 0);
user_pref("layout.css.prefers-color-scheme.content-override", 1);
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);
"""


def pipeline_html(model_save_name: str) -> str:
    """scikit-learn's diagram of the fitted pipeline, zoomed and without doc badges."""
    gs: GridSearchCV = joblib.load(
        (SAVED_MODELS_PATH / model_save_name).with_suffix(".joblib")
    )
    html = DOC_LINK.sub("", estimator_html_repr(gs.best_estimator_))
    return f"<style>html{{zoom:{ZOOM}}}</style>\n{html}"


def screenshot(html_path: Path, png_path: Path) -> None:
    """Render `html_path` with headless Firefox into `png_path`."""
    png_path.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="firefox_profile_") as profile:
        (Path(profile) / "user.js").write_text(USER_PREFS)
        result = subprocess.run(
            [
                str(FIREFOX),
                "--headless",
                "--no-remote",
                "-profile",
                profile,
                f"--window-size={WINDOW_WIDTH}",
                "--screenshot",
                str(png_path.resolve()),
                html_path.resolve().as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        # Firefox can return before the file is flushed, so give it a moment.
        deadline = time.monotonic() + SCREENSHOT_WAIT
        while not png_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.2)
    if not png_path.is_file():
        raise RuntimeError(
            f"Firefox wrote no screenshot at {png_path} "
            f"(exit {result.returncode}): {result.stderr.strip()}"
        )


def autocrop(png_path: Path) -> None:
    """Trim the blank page around the diagram, keeping a small margin."""
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        background = Image.new("RGB", rgb.size, (255, 255, 255))
        bbox = ImageChops.difference(rgb, background).getbbox()
        if bbox is None:
            raise RuntimeError(f"{png_path} is blank")
        left, upper, right, lower = bbox
        cropped = rgb.crop(
            (
                max(left - CROP_MARGIN, 0),
                max(upper - CROP_MARGIN, 0),
                min(right + CROP_MARGIN, rgb.width),
                min(lower + CROP_MARGIN, rgb.height),
            )
        )
        cropped.save(png_path)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "model_save_names",
        nargs="*",
        default=list(DEFAULT_MODELS),
        help="Model save names (without '.joblib' suffix) to draw.",
    )
    parser.add_argument(
        "--html-only",
        action="store_true",
        default=False,
        help="Write the HTML files but do not render PNGs.",
    )
    args = parser.parse_args()

    SAVED_RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    for name in args.model_save_names:
        html_path = SAVED_RESULTS_PATH / f"pipeline_{name.removeprefix('fitted_')}.html"
        html_path.write_text(pipeline_html(name))
        print(f"HTML written to {html_path}")
        if args.html_only:
            continue
        if not FIREFOX.is_file():
            print(f"Firefox not found at {FIREFOX}; no PNG rendered.")
            continue
        png_path = html_path.with_suffix(".png")
        screenshot(html_path, png_path)
        autocrop(png_path)
        print(f"Figure written to {png_path}")


if __name__ == "__main__":
    main()
