# Reproduce the manuscript results

Run the commands below from the repository root. [Data preparation](docs/DATA_PREPARATION.md) lists the required tables and cohort checks. The [results map](docs/RESULTS_MAP.md) connects each table, figure and numerical analysis to its code and outputs.

## Study data

Obtain authorized access to the clinical databases separately. Keep the data, model fits, notebook outputs and patient-level predictions in a protected local working directory. Generated results and caches are ignored by Git.

## Set up the environment

Clone the repository into a short, writable path. The reference environment used Windows, CPython 3.9.13 for the analysis and CPython 3.12.10 for the final PDF layout. The separate environments allow the original numerical packages and PyMuPDF to run on compatible Python versions.

Install R with the packages `grf` and `jsonlite`. The reference run used R 4.6.0, grf 2.6.1 and jsonlite 2.0.0. Set the environment variable `RSCRIPT` to the Rscript executable if it is outside the standard search paths. The manuscript workflow uses `Code/analysis/survival_censor_forest.R`.

Example setup in Windows PowerShell, with the Python launcher installed

```powershell
py -3.9 -m venv .analysis
py -3.12 -m venv .layout
.\.analysis\Scripts\python.exe -m pip install -r Code/requirements.txt
.\.layout\Scripts\python.exe -m pip install -r Code/requirements-render.txt
$env:AF_RENDER_PYTHON = (Resolve-Path .\.layout\Scripts\python.exe).Path
.\.analysis\Scripts\python.exe Code/run_revision.py check
```

On Linux or macOS with both interpreters on the search path

```sh
python3.9 -m venv .analysis
python3.12 -m venv .layout
.analysis/bin/python -m pip install -r Code/requirements.txt
.layout/bin/python -m pip install -r Code/requirements-render.txt
export AF_RENDER_PYTHON="$PWD/.layout/bin/python"
.analysis/bin/python Code/run_revision.py check
```

The check runs synthetic tests of cohort preprocessing, the estimators, patient grouping, nuisance preprocessing, policy values and survival calculations, including the R interface. It also checks the PDF environment. No clinical data are needed for this step. The final layout prefers Arial, with Liberation Sans and DejaVu Sans as alternatives. Other fonts and versions may affect label placement.

## Run the revision

Use the analysis environment's Python for all commands below. Set `AF_RENDER_PYTHON` as above in each session or pass `--render-python` and the path to the layout interpreter. Use a separate working directory for each analysis. Fit files are reused, and regenerated outputs can replace existing files.

1. Place the licensed source CSVs according to [Data preparation](docs/DATA_PREPARATION.md). Run `python Code/run_revision.py reduce` to build the reduced Parquet tables. Skip this step if the original reduced tables are in place.
2. Run `python Code/run_revision.py all`. This starts from the reduced tables, prepares the main inputs, checks the cohort, fits the models and writes the figures and tables. The ten-seed fits, nested cross-validation and SHAP calculations are computationally intensive.
3. For an existing set of authorized study inputs, run the individual steps below, starting at the first one needed. See the input guide before skipping preparation. The survival step needs the reduced clinical observations even when the binary cohort is already present.

| Command | What it produces |
| --- | --- |
| `python Code/run_revision.py prepare` | Historical binary study tables, ID mappings and independent event-time comparison files. |
| `python Code/run_revision.py audit` | Replayed eligibility, counts for Figure 1 and verified local input digests. |
| `python Code/run_revision.py survival` | The 17-hour analysis on the main cohort, including the propensity audit and panels S9–S11. |
| `python Code/run_revision.py binary` | T-learner effects and SHAP, R-outcome AIPW validation, refutation experiments and an intermediate archive of 22 panels including the survival figures. |
| `python Code/run_revision.py numbers` | Table 1, baseline standardized differences, subgroup summaries, overall effects, policy comparisons, distributions and correlations. |
| `python Code/run_revision.py figures` | The 26 data-derived PDFs, including the cohort flowchart and S13 quintile calibration panels. |

## Locate the results

- `output/revision/Figures_1-5_S1-S13.zip` contains the 26 generated files in `Figures/` with the manuscript filenames. The same files are available individually in `output/revision/Figures/`. Figure 1 is drawn from audited counts. The other 25 panels are analytical plots.
- `output/revision_numbers/` contains the numerical summaries and table rows. The sensitivity row for known sex follows the ten baseline rows. See also `output/revision/S13_quintiles.csv`.
- `output/Amiodaron_T_Ranking_R_AIPW/10_Seeds/` contains the binary validation and refutation summaries. `output/Amiodaron_Survival_Hauptkohorte/ten_seed_mean/` contains the survival summaries. Consult `survival_report.json` in the parent directory for support exceptions.
- `tmp/` contains private caches created during fitting. Keep them available for the numbers and figures steps.

## Optional study illustrations

The two Figure 2 illustrations were drawn separately. If you have the PDFs, place `Figure_02a_study_timeline.pdf` and `Figure_02b_causal_ml_workflow.pdf` together in a local directory and run the following command after the binary analysis.

```sh
python Code/run_revision.py figures --artwork path/to/illustrations
```

This creates a 28-file bundle in `output/revision_with_artwork/`. The default 26-file export requires no illustrations.

## Source and verification

The [analysis notebook](analysis/AF_analysis.ipynb) contains the six setup cells used by the fitting scripts. [The input loader](analysis/study_inputs.py) runs them in order and validates each cohort. Use `Code/run_revision.py` for the complete analysis. The [data guide](docs/DATA_PREPARATION.md) describes the historical cohort definition and the separate survival inputs.

The panels were regenerated from the processed study tables and stored ten-seed fits. All 26 generated files matched the reference panels in text and at 144 dpi. The overall AIPW estimates were refitted separately. Reconstruction from reduced tables was tested on samples from both databases. A full retraining from the licensed raw CSVs was not performed.
