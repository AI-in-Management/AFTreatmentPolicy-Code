# Amiodarone for new-onset atrial fibrillation in intensive care

Reproduction package for *Causal machine learning for assessing the real-world effectiveness of amiodarone in critically ill patients with new-onset atrial fibrillation*.

The analysis estimates how the effect of amiodarone varies across intensive care unit (ICU) stays. It uses MIMIC-IV for model development and AmsterdamUMCdb for external validation. The outcomes are hemodynamic stability, rhythm control, rate control and time to hemodynamic stabilization over 17 hours.

## Start here

| Goal | What to do |
| --- | --- |
| Check the installation without patient data | [Install Python and R and run the synthetic tests](Code/README.md#check-the-installation). |
| Reproduce the study with authorized data | [Prepare the 14 source files](Code/docs/DATA_PREPARATION.md#1-prepare-the-source-files), then [run the analysis](Code/README.md#reproduce-the-study). |
| Trace a result in the paper | Look up the [tables and estimates](Code/docs/RESULTS_MAP.md#tables-and-numerical-results) or [figures](Code/docs/RESULTS_MAP.md#figures) to find the program and output file. |

## Data and code availability

This repository includes the [workflow](Code/run_revision.py), [preprocessing code](Code/preprocessing/), [analysis code](Code/analysis/) and synthetic tests. **Reproducing the study results requires separate approval for both databases.** Patient records, fitted models and individual predictions are excluded. Keep inputs, caches and outputs in a protected workspace.

| Source used in the paper | How to obtain the files | Study sample |
| --- | --- | ---: |
| [MIMIC-IV 3.0](https://physionet.org/content/mimiciv/3.0/) | Obtain PhysioNet credentials, complete the required CITI training and sign the data use agreement. Download the hospital and ICU CSVs for version 3.0. | 1,318 stays |
| [AmsterdamUMCdb 1.0.2](https://amsterdammedicaldatascience.nl/) | Apply with an institutional email address, CITI training and a practicing intensivist as a reference. After approval, request the [original CSV release at DANS](https://doi.org/10.17026/dans-22u-f8vd). The code expects the legacy table layout. | 395 stays |

The [data guide](Code/docs/DATA_PREPARATION.md) lists the exact filenames, derived tables, eligibility checks and expected patient counts. Both sources require the CITI *Data or Specimens Only Research* course.

## Computational requirements

The reference setup uses CPython 3.9.13 for analysis, R 4.6.0 for survival models and CPython 3.12.10 for PDF layout. The [setup guide](Code/README.md) lists package versions, installation commands and [runtime and storage measurements](Code/README.md#runtime-and-storage).

## Reproduce the results

After [setup](Code/README.md#check-the-installation), run these commands from the repository root with the analysis environment active and the source CSVs in place.

```sh
python Code/run_revision.py reduce
python Code/run_revision.py all
```

`reduce` builds 16 Parquet tables. **`all` starts from those tables.** It reconstructs and checks both cohorts, fits the models, calculates the estimates and exports the figures. If you already have prepared study files, [choose the appropriate starting step](Code/README.md#reproduce-the-study) to avoid overwriting them.

| Result | Local output |
| --- | --- |
| Table 1 and numerical results | `output/revision_numbers/table1.csv` and other files in `output/revision_numbers/` |
| Figure 1, Figures 3–5 and Figures S1–S13 | 26 PDFs in `output/revision/Figures/` and `output/revision/Figures_1-5_S1-S13.zip` |
| Calibration values for Figure S13 | `output/revision/S13_quintiles.csv` |

Figure 2 consists of two separately drawn illustrations. The [optional artwork step](Code/README.md#optional-study-illustrations) includes them if you supply the PDFs. See [random seeds and verification](Code/README.md#random-seeds-and-verification) for how the estimates were combined and which steps were tested.

## Data references

- Johnson A, Bulgarelli L, Pollard T, et al. (2024). [MIMIC-IV, version 3.0](https://doi.org/10.13026/hxp0-hg59). PhysioNet.
- Elbers PWG. [AmsterdamUMCdb, version 1.0.2](https://doi.org/10.17026/dans-22u-f8vd). DANS Data Station Life Sciences. Database description by [Thoral et al. (2021)](https://doi.org/10.1097/CCM.0000000000004916).
