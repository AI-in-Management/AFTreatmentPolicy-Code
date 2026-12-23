# Reproduce the manuscript results

[Study overview and data access](../README.md) · [Input files and cohort checks](docs/DATA_PREPARATION.md) · [Tables and figures](docs/RESULTS_MAP.md)

You can check the installation with synthetic records. To generate study results, you need authorized access to both clinical databases. The [launcher](run_revision.py) runs the workflow from the command line. It loads the setup cells from the [analysis notebook](analysis/AF_analysis.ipynb) automatically.

## Check the installation

### 1. Get the code and software

Clone the repository into a short, writable path. Open a terminal in the resulting `AFTreatmentPolicy-Code` directory. Run every command below from that directory, which contains `Code/`.

```sh
git clone https://github.com/AI-in-Management/AFTreatmentPolicy-Code.git
```

| Task | Reference version | Dependencies |
| --- | --- | --- |
| Data preparation, analysis and plotting | CPython 3.9.13 | [Analysis packages and versions](requirements.txt) |
| Survival analysis | R 4.6.0 with `Rscript` | `grf` 2.6.1 and `jsonlite` 2.0.0 |
| Final PDF layout | CPython 3.12.10 | [PyMuPDF 2.2](requirements-render.txt) |

Install both Python versions and R. The separate Python environments keep the numerical packages and PDF renderer on their respective reference versions. The renderer prefers Arial and falls back to Liberation Sans or DejaVu Sans. Changing fonts can move labels.

### 2. Install the R packages

In the R console, install any missing packages, then check the versions against the table. The installation command uses the versions currently available from CRAN.

```r
install.packages(c("grf", "jsonlite"), repos = "https://cloud.r-project.org")
packageVersion("grf")
packageVersion("jsonlite")
```

If Python cannot find `Rscript`, set the `RSCRIPT` environment variable to the full path of the executable in the terminal you use for the analysis.

### 3. Create the Python environments

Choose the block for your system. Run it once per clone.

**Windows PowerShell** with the Python launcher

```powershell
py -3.9 -m venv .analysis
py -3.12 -m venv .layout
.\.analysis\Scripts\python.exe -m pip install -r Code/requirements.txt
.\.layout\Scripts\python.exe -m pip install -r Code/requirements-render.txt
```

**Linux or macOS** with both Python versions on the search path

```sh
python3.9 -m venv .analysis
python3.12 -m venv .layout
.analysis/bin/python -m pip install -r Code/requirements.txt
.layout/bin/python -m pip install -r Code/requirements-render.txt
```

### 4. Start a session and run the tests

Repeat the block for your system when you open a new terminal. It selects the analysis interpreter and tells the launcher where to find the PDF renderer.

**Windows PowerShell**

```powershell
.\.analysis\Scripts\Activate.ps1
$env:AF_RENDER_PYTHON = (Resolve-Path .\.layout\Scripts\python.exe).Path
python Code/run_revision.py check
```

**Linux or macOS**

```sh
. .analysis/bin/activate
export AF_RENDER_PYTHON="$PWD/.layout/bin/python"
python Code/run_revision.py check
```

If PowerShell blocks activation, set `AF_RENDER_PYTHON` as shown above and replace `python` at the start of each command with `.\.analysis\Scripts\python.exe`. You can also pass the layout interpreter with `--render-python`.

A successful check prints `OK` after the synthetic tests and then the PyMuPDF version. It exercises preprocessing, patient grouping, estimation, policy evaluation and survival calculations, including the R interface. It does not read clinical records or generate manuscript estimates.

## Reproduce the study

Choose **one** starting point. Use a fresh protected working directory for a new analysis. The programs can reuse cached models and overwrite files with matching names.

### From the original CSVs

Place the [14 uncompressed CSVs](docs/DATA_PREPARATION.md#1-prepare-the-source-files) in the specified directories. Run each command after the previous one succeeds.

```sh
python Code/run_revision.py reduce
python Code/preprocessing/rebuild_manuscript_inputs.py --check-only
python Code/run_revision.py all
```

The middle command checks that all 16 reduced tables are present. Expect `Found 16 required reduced tables.` The `all` command starts at `prepare` and runs the six stages below in order.

### From existing study files

- **All 16 reduced Parquet tables available** — skip `reduce` and run the last two commands above.
- **Prepared cohorts, patient mappings and comparison CSVs available** — keep the reduced tables, too. [Check the required files](docs/DATA_PREPARATION.md#2-reconstruct-the-study-inputs), then run the stages below individually from `audit` through `figures`. Using `all` would rebuild the prepared files.
- **Only Table 1 needed** — with the prepared cohort tables in place, run `python Code/analysis/revision_numbers.py --tables-only`. This produces the baseline tables and cohort counts without fitting models.

### Stages in execution order

| Command | What it does |
| --- | --- |
| `python Code/run_revision.py prepare` | Reconstructs both cohorts, maps stays to patients and builds independent event-time comparisons. |
| `python Code/run_revision.py audit` | Validates the cohort files, replays eligibility and checks the counts for Figure 1. Expect 1,318 complete MIMIC-IV stays and 395 AmsterdamUMCdb stays. |
| `python Code/run_revision.py survival` | Uses the reduced observations to fit the 17-hour time-to-event models and produce Figures S9–S11. |
| `python Code/run_revision.py binary` | Fits models for the three binary outcomes, computes feature contributions and runs validation and refutation analyses. Combines these results with the survival panels into an intermediate archive of 22 PDFs. |
| `python Code/run_revision.py numbers` | Uses the fitted models to summarize effects, subgroups and policy comparisons. Fits the overall average treatment effects separately. |
| `python Code/run_revision.py figures` | Adds the four calibration panels for S13 and writes the final 26 PDFs. |

Keep `tmp/` and `output/` until all stages finish. The final export needs the intermediate archive, fitted predictions and prepared cohorts. If the cohort check fails, verify the source versions and [expected counts](docs/DATA_PREPARATION.md#3-audit-the-cohort-before-fitting) before fitting.

## Runtime and storage

- **Installation check.** On 64-bit Windows 11 with an Intel Core Ultra 5 225U (12 cores, 14 logical processors) and 32 GB of RAM, cloning the repository and installing both Python environments took about six minutes with some packages cached. R and both R packages were already installed. The `check` command took 12 seconds, including 89 synthetic tests and the PDF dependency check. The Linux and macOS instructions have not been tested.
- **Data preparation.** The 14 uncompressed CSVs occupied about 151 GB and the 16 reduced Parquet tables about 2.6 GB. Allow additional space for downloads, environments, temporary files, model caches and results. The reducer reads large files in chunks of one million rows but combines retained rows in memory.
- **Model fitting.** The survival stage launches five workers, each handling two seeds. See `tmp/main_cohort_survival/fit_*.log` for progress. Earlier runs took roughly 15–21 minutes for a batch of five binary reference fits and about seven minutes per outcome for ten T-learner fits with feature contributions. Those runs used parallel jobs. The full workflow also includes preprocessing, cross-validation, refutation analyses and rendering. End-to-end runtime and peak memory have not been measured.

## Find the outputs

| Result | Location |
| --- | --- |
| Table 1, cohort counts, effect estimates and comparisons | `output/revision_numbers/` |
| Flowchart and 25 analytical PDFs | `output/revision/Figures/` or `output/revision/Figures_1-5_S1-S13.zip` |
| S13 calibration summaries | `output/revision/S13_quintiles.csv` |
| Binary validation and refutation summaries | `output/Amiodaron_T_Ranking_R_AIPW/10_Seeds/` |
| Survival summaries and propensity checks | `output/Amiodaron_Survival_Hauptkohorte/ten_seed_mean/` and `survival_report.json` in its parent directory |

The [results map](docs/RESULTS_MAP.md) lists the output filenames, units and source functions for each analysis.

### Optional study illustrations

The authors drew Figure 2 separately. To include it, put `Figure_02a_study_timeline.pdf` and `Figure_02b_causal_ml_workflow.pdf` in one directory. After the binary stage, replace `path/to/illustrations` with that directory and run the command below.

```sh
python Code/run_revision.py figures --artwork path/to/illustrations
```

This creates a separate 28-file bundle in `output/revision_with_artwork/`.

## Random seeds and verification

The [fitting code](analysis/paper_seed_fits.py) defines ten base seeds (1–10) and fixed offsets for different outcomes. The [aggregation code](analysis/paper_seed_plots.py) aligns predictions by stay and gives all ten runs equal weight. The first run determines which stays pass the fixed propensity cutoffs for binary validation. It also sets some shared plot scales.

The [overall hemodynamic effect](analysis/revision_numbers.py) uses a separate model fit per fold. Its [cross-validation](analysis/AF_analysis.ipynb) selects forest hyperparameters.

The 26 data-derived PDFs were regenerated from the processed study tables and saved fits. Their text and rendered images at 144 dpi matched the reference panels. The overall effects were refitted separately. [Reconstruction from reduced tables](docs/DATA_PREPARATION.md#reconstruction-checks) was tested on samples from both databases. A complete run from raw CSVs through retraining and final export has not been verified.
