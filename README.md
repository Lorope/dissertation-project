# Dissertation Project

Loïc Péron's MSc Data Science dissertation code repository.

## Setup

Everything runs through [uv](https://docs.astral.sh/uv/). [Install it](https://docs.astral.sh/uv/getting-started/installation/),
then from the repo root:

```bash
uv sync
```

Two extras dependencies:

- **SWI-Prolog** (`swipl` on your `$PATH`) for running Aleph and PyGol.
- **A LaTeX distribution** with `latexmk` to rebuild the report.

**Run everything from the repo root.** Paths are relative to the working directory, and Aleph/PyGol
drop scratch dirs (`aleph/`, `pygol_files/`, `tmp/`) there while fitting. Those are gitignored and
safe to delete.

## What's already here

The mammograms are ~96 GB, so they aren't included, but can be obtained by running the radiomics pipeline. Everything downstream is:

- `cbis-ddsm-r/data/CBIS-DDSM-R/csv/` — the radiomics pipeline output (`cbis-ddsm-r-dataset.csv`)
- `artifacts/data/roi_retention_audit.csv` — the ROI-retention audit (this one does need the DICOMs but has already been generated here)
- `artifacts/data/*.pkl` — the train/test split
- `artifacts/models/*.joblib` — the grid-searched models
- `artifacts/results/` — tables and figures

The only two things you can't re-run without the images are `roi_audit` and `explain_example`.

## Running the experiment

In order, from the repo root:

```bash
uv run roi_audit
uv run data
uv run gridsearch <model> [--no_rad | --no_cli]
```

**`roi_audit`** needs the DICOMs — skip it, its output is already in `artifacts/data/`.

**`data`** rebuilds the train/test split from the CSV + audit. Masses only by default; `--exclude mass`
flips it to calcifications.

**`gridsearch`** takes one of `aleph`, `pygol`, `catboost`, `rulefit`, `random_forest`, `svc`. No flag =
clinical + radiomics, `--no_rad` = clinical only, `--no_cli` = radiomics only; `--n_jobs` controls
parallelism. Saves to `artifacts/models/fitted_<model>[_cli][_rad].joblib`. The full search is 18 runs
and takes hours — all 18 are already fitted in `artifacts/models/`, so skip this
unless you're reproducing it.

Then the tables and figures, in any order:

```bash
uv run results                              # holdout + CV tables, feature-block contributions
uv run rules_analysis fitted_aleph_cli_rad  # rule coverage (--table for both ILP models)
uv run roc_analysis
uv run correlation_analysis
uv run binning_analysis <feature>           # what optbinning did to one feature
uv run pipeline_diagram                     # needs headless Firefox
uv run explain_example                      # needs the DICOMs
```

Output goes to `artifacts/results/`. These have already been generated here.

## Regenerating the radiomics pipeline

See [`cbis-ddsm-r/README.md`](cbis-ddsm-r/README.md) for what each stage does — ignore its conda
instructions, it's a `uv` workspace member here. `cd cbis-ddsm-r`, then:

```bash
uv run --package cbis-ddsm-r python pipeline/run_downloader.py
uv run --package cbis-ddsm-r python pipeline/run_metadata_processor.py
uv run --package cbis-ddsm-r python pipeline/run_image_processing.py
uv run --package cbis-ddsm-r python pipeline/run_radiomics.py
uv run --package cbis-ddsm-r python pipeline/run_dataset_construction.py
```

Output ends up in `cbis-ddsm-r/data/CBIS-DDSM-R/`, which is what the experiment reads.

## Repository structure

- `src/dissertation_project/` — the package: sklearn transformers, the Aleph/PyGol bridges, and the
  experiment scripts in `experiment/`
- `cbis-ddsm-r/` — [CBIS-DDSM-R](https://github.com/helloerikaaa/cbis-ddsm-r), forked and modified
- `pyswip/` — [PySwip](https://github.com/yuce/pyswip), modified to run on Apple Silicon
- `artifacts/` — data, models, results
- `report/` — the LaTeX report

## Building the report

```bash
cd report && make
```

The PDF ends up in `report/out_dir/main_updated.pdf`.
