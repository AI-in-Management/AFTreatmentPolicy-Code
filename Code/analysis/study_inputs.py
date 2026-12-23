"""Load the shared manuscript analysis functions and validate both study cohorts."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def validate_input_contract(ns):
    """Check array/schema integrity; return aggregates without patient/stay IDs."""
    required = ("miiv", "aumc", "X_miiv_imp", "X_aumc_mat", "MODE_IMPUTE_INDICES")
    missing = [key for key in required if key not in ns]
    if missing:
        raise ValueError(f"Input contract is missing namespace fields: {missing}")
    identifier_names = {"patientid", "subjectid", "stayid", "hadmid", "admissionid"}
    checked = {}

    def matrix(values, label):
        try:
            values = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}: numeric feature values are required.") from exc
        if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
            raise ValueError(f"{label}: a nonempty two-dimensional feature matrix is required.")
        if np.isinf(values).any():
            raise ValueError(f"{label}: features must be finite or NaN, not infinity.")
        return values

    def aligned_vector(values, n, label, binary=False, unique=False):
        values = np.asarray(values)
        if values.ndim != 1 or len(values) != n or pd.isna(values).any():
            raise ValueError(f"{label}: values must be aligned one-dimensional arrays without missing entries.")
        if values.dtype.kind in "iuf" and not np.isfinite(values).all():
            raise ValueError(f"{label}: infinite entries are invalid.")
        if values.dtype.kind in "OUS" and any(isinstance(value, str) and not value.strip() for value in values):
            raise ValueError(f"{label}: blank identifiers are invalid.")
        if binary and not np.isin(values, [0, 1]).all():
            raise ValueError(f"{label}: expected binary 0/1 values.")
        if unique and pd.Series(values).duplicated().any():
            raise ValueError(f"{label}: stay IDs must be unique within the cohort.")
        return values

    for key, label in (("miiv", "MIMIC-IV"), ("aumc", "AUMCdb")):
        cohort = ns[key]
        missing = [field for field in ("feature_names", "raw_X", "Y", "W", "patient_ids", "stay_ids") if field not in cohort]
        if missing:
            raise ValueError(f"{label}: missing cohort fields {missing}")
        names = list(cohort["feature_names"])
        if not names or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError(f"{label}: feature names must be nonempty, unique strings.")
        if any("".join(character for character in name.casefold() if character.isalnum()) in identifier_names for name in names):
            raise ValueError(f"{label}: patient/stay/admission identifiers must not be covariates.")
        raw = matrix(cohort["raw_X"], f"{label} raw_X")
        if raw.shape[1] != len(names):
            raise ValueError(f"{label}: raw_X width does not match its native feature order.")
        n = len(raw)
        y = aligned_vector(cohort["Y"], n, f"{label} Y", binary=True)
        w = aligned_vector(cohort["W"], n, f"{label} W", binary=True)
        patients = aligned_vector(cohort["patient_ids"], n, f"{label} patient_ids")
        stays = aligned_vector(cohort["stay_ids"], n, f"{label} stay_ids", unique=True)
        if "adm" not in names:
            raise ValueError(f"{label}: the admission covariate adm is required.")
        admission = raw[:, names.index("adm")]
        observed_admission = admission[np.isfinite(admission)]
        if not np.isin(observed_admission, [0, 1, 2, 3, 4]).all():
            raise ValueError(f"{label}: adm must contain codes 0..4 or NaN.")
        frame = cohort.get("df")
        if isinstance(frame, pd.DataFrame):
            if len(frame) != n or not np.array_equal(frame.index.to_numpy(), stays):
                raise ValueError(f"{label}: source-table stay order does not match the cohort arrays.")
            for column, values in ((ns.get("OUTCOME_COL", "hemo_control"), y),
                                   (ns.get("TREATMENT_COL", "treated"), w), ("patient_id", patients)):
                if column not in frame or not np.array_equal(frame[column].to_numpy(), values):
                    raise ValueError(f"{label}: source-table {column} is not aligned with the cohort arrays.")
        checked[key] = dict(names=names, raw=raw, summary=dict(
            cohort=label, n_stays=n, n_patients=int(pd.Series(patients).nunique()),
            n_native_features=len(names), n_treated=int((w == 1).sum()), n_controls=int((w == 0).sum()),
            n_outcome_1=int((y == 1).sum()), n_outcome_0=int((y == 0).sum()),
            n_treated_outcome_1=int(((w == 1) & (y == 1)).sum()),
            n_control_outcome_1=int(((w == 0) & (y == 1)).sum()),
            missing_feature_cells=int(np.isnan(raw).sum()),
            missing_feature_fraction=float(np.isnan(raw).mean()),
            features_with_missing_values=int(np.isnan(raw).any(axis=0).sum()),
            admission_counts={str(code): int((admission == code).sum()) for code in range(5)},
            admission_missing=int(np.isnan(admission).sum()),
            native_feature_order=names,
        ))

    names = checked["miiv"]["names"]
    if len(names) < 3 or names[2] != "adm":
        raise ValueError("MIMIC-IV/model feature order must place adm at column index 2.")
    modes = tuple(ns["MODE_IMPUTE_INDICES"])
    if (any(isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
            or not 0 <= index < len(names) for index in modes)
            or len(set(modes)) != len(modes) or 2 not in modes):
        raise ValueError("Mode-imputation indices must be unique valid integers and include adm index 2.")
    prepared_miiv = matrix(ns["X_miiv_imp"], "MIMIC-IV prepared matrix")
    if not np.array_equal(prepared_miiv, checked["miiv"]["raw"], equal_nan=True):
        raise ValueError("MIMIC-IV prepared matrix does not match raw_X row/feature order and missingness.")
    native_aumc_names = checked["aumc"]["names"]
    if any(name not in native_aumc_names for name in names):
        raise ValueError("AUMCdb native features do not cover the MIMIC-IV model feature schema.")
    permutation = [native_aumc_names.index(name) for name in names]
    expected_aumc = checked["aumc"]["raw"][:, permutation]
    prepared_aumc = matrix(ns["X_aumc_mat"], "AUMCdb prepared matrix")
    if not np.array_equal(prepared_aumc, expected_aumc, equal_nan=True):
        raise ValueError("AUMCdb prepared matrix does not match raw_X reordered into the MIMIC-IV feature schema.")
    return dict(
        contract_version=1, status="passed", input_dir=str(ns.get("DATA_DIR", ns.get("ANALYSIS_INPUT_DIR", "unspecified"))),
        model_feature_order=names, n_model_features=len(names), admission_model_index=2,
        admission_allowed_codes=[0, 1, 2, 3, 4], mode_impute_indices=[int(index) for index in modes],
        aumc_native_to_model_column_indices=permutation,
        cohorts={key: result["summary"] for key, result in checked.items()},
        interpretation="Input integrity checks and aggregate cohort counts only; external outcomes do not select models.",
    )


def load_namespace(input_dir=None):
    """Run the six setup cells in order and validate the resulting cohort arrays."""
    notebook = Path(__file__).with_name("AF_analysis.ipynb")
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    setup = [cell for cell in cells if cell["cell_type"] == "code"]
    if len(setup) != 6:
        raise ValueError(f"Expected six setup cells in {notebook.name}, found {len(setup)}.")

    namespace = {"__name__": "__robustness_setup__"}
    if input_dir is not None:
        input_dir = (ROOT / input_dir).resolve(strict=True)
        for cohort in ("miiv", "aumc"):
            for suffix in ("main", "main_with_ids"):
                path = input_dir / f"df_{cohort}_{suffix}.parquet"
                if not path.is_file():
                    raise FileNotFoundError(path)
        namespace["ANALYSIS_INPUT_DIR"] = input_dir

    # The notebook locates the project by walking up from the working directory.
    previous = Path.cwd()
    try:
        os.chdir(ROOT)
        for number, cell in enumerate(setup, start=1):
            source = "".join(cell["source"])
            exec(compile(source, f"{notebook.name} (code cell {number})", "exec"), namespace)
    finally:
        os.chdir(previous)
    validate_input_contract(namespace)
    return namespace


def patient_fold_labels(ns, treatment, count, seed):
    """Recover the manuscript's patient-grouped splits without fitting a model."""
    groups = ns["make_stratified_kfold_indices"](
        treatment, K=count, seed=seed, group_ids=ns["miiv"]["patient_ids"])
    labels = np.zeros(len(treatment), dtype=int)
    for number, indices in enumerate(groups, 1):
        if (labels[indices] != 0).any():
            raise ValueError("A stay appears in multiple validation folds")
        labels[indices] = number
    if len(groups) != count or (labels == 0).any():
        raise ValueError("Incomplete validation folds")
    return labels
