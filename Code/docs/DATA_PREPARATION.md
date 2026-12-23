# Study inputs and cohort reconstruction

The manuscript analysis used the stored historical binary cohort and rebuilt
the 17-hour time-to-event outcome on its complete cases. Run all commands from
the repository root in a protected working directory. Clinical tables,
patient identifiers, fitted models, and individual predictions are excluded
from the repository. Treat generated files in `data/`, `tmp/`,
`Code/analysis/output/` and `output/` as private study material.

The project launcher runs the steps below with `python Code/run_revision.py reduce`,
`python Code/run_revision.py prepare`, and `python Code/run_revision.py audit`, respectively.
The `all` command starts at `prepare`, so it expects reduced tables already in
place. With the original authorized study inputs, start at `audit` to preserve
the existing files.

## 1. Prepare the source files

Follow the [access instructions](../../README.md#data-and-code-availability) for both databases.
Use [MIMIC-IV 3.0](https://physionet.org/content/mimiciv/3.0/) and the
[original AmsterdamUMCdb 1.0.2 release](https://doi.org/10.17026/dans-22u-f8vd).
The AmsterdamUMCdb OMOP release uses a different schema.
Extract the 14 CSV files into the directories below, preserving the original column names.
See the [MIMIC-IV documentation](https://mimic.mit.edu/docs/iv/) and the
[AmsterdamUMCdb table definitions](https://github.com/AmsterdamUMC/AmsterdamUMCdb/wiki) for field descriptions.

| Directory under the project root | Required CSVs |
| --- | --- |
| `data/miiv/icu/` | `icustays.csv`, `chartevents.csv`, `inputevents.csv`, `procedureevents.csv` |
| `data/miiv/hosp/` | `admissions.csv`, `patients.csv`, `services.csv`, `labevents.csv`, `prescriptions.csv` |
| `data/aumc/AmsterdamUMCdb-v1.0.2/` | `admissions.csv`, `drugitems.csv`, `listitems.csv`, `numericitems.csv`, `processitems.csv` |

Use a fresh working directory. The following commands create files and replace files
with the same names. The first command scans large event tables. Allow ample
memory and disk space for the retained rows and intermediate files.

```sh
python Code/run_revision.py reduce
python Code/preprocessing/rebuild_manuscript_inputs.py --check-only
```

The subset builder uses the project's concept dictionary and generates the
16 Parquet tables needed by the two sites. The subset builder resolves
paths relative to the project, selects the needed tables, reads one million
CSV rows per chunk, enforces consistent text types across chunks for mixed
fields and runs both admission-time calculations. If the study's
original reduced tables are available locally, start with the second command.
It checks for the following files with the extension `.parquet`.

| Directory | Required table names |
| --- | --- |
| `data/miiv/reduced/` | `adm_info`, `admissions`, `chartevents`, `icustays`, `inputevents`, `labevents`, `patients`, `prescriptions`, `procedureevents`, `services` |
| `data/aumc/reduced/` | `adm_info`, `admissions`, `drugitems`, `listitems`, `numericitems`, `processitems` |

## 2. Reconstruct the study inputs

```sh
python Code/run_revision.py prepare
python Code/preprocessing/rebuild_manuscript_inputs.py --verify-only
```

The launcher reconstructs both sites. To prepare just one site, run
`python Code/preprocessing/rebuild_manuscript_inputs.py --sites miiv` or substitute
`aumc` for `miiv`. Prepare both sites before running the verification command.
Sites are split into batches after the original rhythm screen. The cohort
selection and percentage outcomes use the historical routines included
in `Code/preprocessing/historical/`. Portability edits redirect imports and file
paths, remove the old command-line entry point and select the numeric heart
rate column before aggregating it with pandas. The loader, concept dictionary,
configuration and patient mapping are shared with the current code.

The builder creates three files per site. Replace `{site}` with `miiv` or `aumc`.

| File | Role |
| --- | --- |
| `data/final/amio/df_{site}_main.parquet` | Historical binary cohort with a unique `stay_id` index, clinical variables, covariates, treatment and outcomes. |
| `data/final/amio/df_{site}_main_with_ids.parquet` | Same stays, explicit `stay_id` and `patient_id` columns. The mapping uses `subject_id` for MIMIC-IV and `patientid` for AmsterdamUMCdb. Multiple stays by one patient share a cross-validation group. |
| `Code/analysis/output/paper_inputs_no_hr/df_{site}_survival.csv` | Independently generated event times using the current preprocessing functions with the baseline heart-rate restriction disabled. The survival code uses these only to check stays with matching index time, treatment and baseline measurements. |

If the four original main Parquet files and the two survival comparison files
are already available to authorized investigators, skip the reconstruction and
run `--verify-only`. That check validates binary inputs. The survival program
performs its own checks and also needs the reduced source tables. It can read a
comparison CSV from `data/final/amio/` when the primary comparison path is absent.

## 3. Audit the cohort before fitting

The audit validates the prepared files, replays eligibility, compares index
times and treatment assignments, and checks all Figure 1 counts. It records
the verified local Parquet digests in
`tmp/cohort_audit/legacy_cohort_flow_counts.json`. The manuscript reference
in `Code/analysis/legacy_cohort_flow_counts.json` stays unchanged. Figure 1
and the survival analysis accept the original files or a local serialization
verified against the same cohort counts, treatment and index times. Repeat the
audit when the files change or when you clear the local audit directory.

```sh
python Code/run_revision.py audit
```

The main analysis keeps stays with observed treatment, hemodynamic stability,
rhythm control and rate control. There is no baseline heart-rate restriction.
To generate Table 1 before fitting the models, run
`python Code/analysis/revision_numbers.py --tables-only`. The full `numbers`
step requires the completed survival and binary fits.

| Site | Eligible stays | Complete stays | Distinct patients in complete stays | Treated stays |
| --- | ---: | ---: | ---: | ---: |
| MIMIC-IV | 1,379 | 1,318 | 1,287 | 80 |
| AmsterdamUMCdb | 425 | 395 | 391 | 80 |

The reconstruction checks these totals, group-specific outcome counts and
digests of the full ordered stay and patient sequences against the original
binary inputs. The independent event-time check runs inside
`Code/analysis/main_cohort_survival.py`. That program derives the survival
analysis cohort from the complete historical stays, retrieves their source
observations and writes the actual survival inputs to
`tmp/main_cohort_survival/analysis_input/`.

## Reconstruction checks

The historical selection code comes from the original Figure 1 audit. The
binary outcome reconstruction uses the same snapshot with a strict fraction
greater than two thirds and a rate outcome at or below 110 bpm. Use the
launcher above to apply the manuscript cohort settings.

The original stored tables were checked in both cohorts. Synthetic records
exercised the reduced-table builder. Sample runs from the reduced clinical
tables covered 54 AmsterdamUMCdb and 64 MIMIC-IV binary records and 67
AmsterdamUMCdb and 82 MIMIC-IV survival comparison records. These samples
overlap. A full rebuild from the licensed raw CSV files was not performed.
