"""Fixed MIMIC-trained T-learner ranking for external AUMC benefit groups.

Only MIMIC outcomes and treatments are used for fitting. AUMC supplies features
only; external outcomes, treatments and patient groups are never accessed.
This module returns full-row probability differences and does not form groups,
select models, evaluate scores or impose a favorable ordering of group effects.
"""
from __future__ import annotations

import hashlib
import json

from joblib import parallel_backend
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from external_model_validation import _arrays, _parameters
from fold_safe_preprocessing import TrainOnlyImputer
from t_learner import BinaryTLearner, _probability_prediction


def array_hash(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        arr = np.asarray(value)
        digest.update(str(arr.shape).encode())
        if arr.dtype.kind in "biuf":
            arr = np.asarray(arr, dtype="<f8").copy()
            arr[np.isnan(arr)] = np.nan
            digest.update(arr.tobytes())
        else:
            digest.update(json.dumps(arr.astype(str).tolist(), separators=(",", ":")).encode())
    return digest.hexdigest()


def _inputs(ns, outcome_key):
    source = ns["miiv"]
    X, y, w, patients = _arrays(
        source["raw_X"], source[outcome_key], source["W"], source["patient_ids"]
    )
    names = list(source["feature_names"])
    if not names or len(names) != X.shape[1] or len(set(names)) != len(names):
        raise ValueError("MIMIC raw columns must match unique feature names in model order.")
    stays = np.asarray(source["stay_ids"])
    if (stays.ndim != 1 or len(stays) != len(y) or pd.isna(stays).any()
            or len(np.unique(stays)) != len(stays)):
        raise ValueError("Unique, observed MIMIC stay identifiers must align with training rows.")
    if np.unique(w).size != 2:
        raise ValueError("Both MIMIC treatment arms are required to fit the T-learner.")

    # These are the only AUMC cohort keys permitted in the ranker.
    native = list(ns["aumc"]["feature_names"])
    raw = np.asarray(ns["aumc"]["raw_X"], dtype=float)
    external = np.asarray(ns["X_aumc_mat"], dtype=float)
    if (len(set(native)) != len(native) or set(names) != set(native)
            or external.ndim != 2 or not len(external)
            or external.shape[1] != len(names)
            or raw.shape != (len(external), len(native))
            or np.isinf(external).any()):
        raise ValueError("AUMC raw features must match the unique MIMIC feature schema.")
    expected = raw[:, [native.index(name) for name in names]]
    if not np.array_equal(external, expected, equal_nan=True):
        raise ValueError("AUMC model features are not aligned to the raw MIMIC feature order.")
    modes = np.asarray(ns["MODE_IMPUTE_INDICES"])
    if modes.ndim != 1 or (len(modes) and (
            modes.dtype.kind not in "iu" or modes.min() < 0 or modes.max() >= X.shape[1]
            or len(np.unique(modes)) != len(modes))):
        raise ValueError("Mode-imputation indices must be unique valid MIMIC feature positions.")
    return X, y, w, patients, stays, names, external


def fit_mimic_t_ranker(ns, *, outcome_key, seed):
    """Fit one fixed two-arm MIMIC model and predict every aligned AUMC row.

    The full-source model seed is ``seed + 40000``: the existing external
    T-family role offset, without a fold offset. Preprocessing is fitted within
    each MIMIC treatment arm. Repeated stays from one patient are allowed;
    stay IDs must be unique and patient IDs must be observed for every row.
    """
    X, y, w, patients, stays, names, external = _inputs(ns, outcome_key)
    settings = _parameters(ns, seed)
    model_seed = int(seed) + 40000
    params = dict(
        t_params=dict(settings["t_params"]), mode_indices=list(settings["mode_indices"]),
        seed=int(seed), model_seed=model_seed, tuning=False,
    )
    pipeline = Pipeline([
        ("impute", TrainOnlyImputer(tuple(params["mode_indices"]))),
        ("model", RandomForestClassifier(random_state=model_seed, **params["t_params"])),
    ])
    model = BinaryTLearner(pipeline).fit(X, y, w)
    with parallel_backend("sequential"):
        mu0 = _probability_prediction(model.model0_, external)
        mu1 = _probability_prediction(model.model1_, external)
    tau = mu1 - mu0
    train_hash = array_hash(X, y, w, patients, stays, names, params["mode_indices"])
    evaluation_hash = array_hash(external, names)
    return dict(
        tau=tau, mu0=mu0, mu1=mu1, ntrain=len(y),
        npatients=int(pd.Series(patients).nunique()), n_eval=len(external),
        arm_counts=dict(model.arm_counts_), arm_outcome_counts=dict(model.arm_outcome_counts_),
        params=params, model_seed=model_seed, seed=int(seed), outcome_key=outcome_key,
        feature_names=names, train_input_sha256=train_hash,
        evaluation_features_sha256=evaluation_hash,
        input_sha256=array_hash(train_hash, evaluation_hash),
        prediction_sha256=array_hash(tau, mu0, mu1),
        n_fits=1, fit_counts=dict(t_learner=1, t_arm_models=2),
        training_cohort="MIMIC", prediction_cohort="AUMC", external_labels_used=False,
    )
