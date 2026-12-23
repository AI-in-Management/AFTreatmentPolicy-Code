# Atrial fibrillation treatment policy

Reproduction code for *Causal machine learning for assessing the real-world effectiveness of amiodarone in critically ill patients with new-onset atrial fibrillation*.

The Python and R workflow reconstructs the study cohorts, fits the models, calculates treatment effects and generates tables and 26 data-derived figure panels. The two study-design illustrations can be added separately.

## Start here

1. [Set up the Python and R environments](Code/README.md#set-up-the-environment).
2. Run `python Code/run_revision.py check` from the repository root with the analysis environment active and `AF_RENDER_PYTHON` configured. The tests use synthetic data.
3. For the full analysis, follow the [data preparation guide](Code/docs/DATA_PREPARATION.md) and [run the workflow](Code/README.md#run-the-revision).

The [results map](Code/docs/RESULTS_MAP.md) identifies the source functions and output files for individual tables, estimates and figures.

## Data access

Reproduction requires authorized access to [MIMIC-IV 3.0](https://physionet.org/content/mimiciv/3.0/) and [AmsterdamUMCdb 1.0.2](https://amsterdammedicaldatascience.nl/#amsterdamumcdb). No patient records, model fits or individual predictions are distributed here. Keep study inputs and generated outputs in a protected local environment.
