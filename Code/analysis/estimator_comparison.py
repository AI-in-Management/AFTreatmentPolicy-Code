"""Fit the DR-learner and causal forest used in Figure S8."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .fold_safe_preprocessing import TrainOnlyImputer, encode_missing_for_econml
except ImportError:
    from fold_safe_preprocessing import TrainOnlyImputer, encode_missing_for_econml


def _finite_effect(values, n_rows, label):
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) != n_rows or not np.isfinite(values).all():
        raise ValueError(f"{label}: expected {n_rows} finite effects in the external row order.")
    return values


def run_matched_comparison(ns: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compare full-MIMIC models on identical AUMC rows without using AUMC Y/T.

    The full MIMIC R-learner is the fitting reference. Nuisance model
    settings, their random seeds, training rows, and internal folds are matched
    to that primary full-MIMIC fit. DR and CF retain their own estimating
    equations. No hyperparameter or seed is selected using model agreement.
    """
    from econml.dml import CausalForestDML
    from econml.dr import DRLearner

    required = [
        "X_miiv_imp", "X_aumc_mat", "miiv", "aumc", "tau_aumc_rank_all",
        "make_stratified_kfold_indices", "_fold_indices_to_cv",
        "_safe_binary_group_cv_splits", "_rf_classifier", "_rf_regressor",
        "FOREST_PARAMS", "RLEARNER_TAU_PARAMS", "MODE_IMPUTE_INDICES",
    ]
    missing = [name for name in required if name not in ns]
    if missing:
        raise ValueError(f"Matched estimator comparison is missing inputs: {missing}")
    if ns.get("RLEARNER_TUNING", False):
        raise ValueError("Matched comparison expects the prespecified, untuned primary R-learner.")
    x_train = np.asarray(ns["X_miiv_imp"], dtype=float)
    x_eval = np.asarray(ns["X_aumc_mat"], dtype=float)
    y = np.asarray(ns["miiv"]["Y"], dtype=float).reshape(-1)
    w = np.asarray(ns["miiv"]["W"], dtype=int).reshape(-1)
    groups = np.asarray(ns["miiv"].get("patient_ids", []))
    stay_ids = np.asarray(ns["aumc"].get("stay_ids", []))
    if x_train.ndim != 2 or x_eval.ndim != 2 or x_train.shape[1] != x_eval.shape[1]:
        raise ValueError("MIMIC and AUMC feature matrices must have the same ordered columns.")
    if not (len(x_train) == len(y) == len(w) == len(groups)) or pd.isna(groups).any():
        raise ValueError("MIMIC features, targets, and patient IDs are not aligned.")
    if not np.isin(y, [0, 1]).all() or not np.isin(w, [0, 1]).all():
        raise ValueError("Expected binary outcome and treatment coded as 0/1.")
    if len(stay_ids) != len(x_eval) or pd.isna(stay_ids).any() or pd.Series(stay_ids).duplicated().any():
        raise ValueError("Unique, nonmissing AUMC stay IDs are required in prediction row order.")
    if len(x_eval) < 2:
        raise ValueError("At least two external rows are required for correlations.")
    r_tau = _finite_effect(ns["tau_aumc_rank_all"], len(x_eval), "R-learner")
    if "rlearner_full" in ns and "predict_rlearner_tau" in ns:
        current_r_tau = _finite_effect(
            ns["predict_rlearner_tau"](ns["rlearner_full"], x_eval), len(x_eval), "live R-learner"
        )
        if not np.allclose(r_tau, current_r_tau, rtol=1e-10, atol=1e-12):
            raise ValueError("Primary R effects do not match the live full-MIMIC model on these AUMC rows.")

    model_seed = int(ns.get("MASTER_SEED", 1)) + 99991
    inner_split_seed = int(ns.get("RLEARNER_SPLIT_SEED", ns.get("MASTER_SEED", 1))) + 99991 + 404
    n_cv = ns["_safe_binary_group_cv_splits"](
        w, groups, requested=int(ns.get("PROPENSITY_CALIBRATION_CV", 5))
    )
    if n_cv < 2:
        raise ValueError("At least two patient groups in each treatment arm are required.")
    folds = ns["make_stratified_kfold_indices"](w, K=n_cv, seed=inner_split_seed, group_ids=groups)
    cv = ns["_fold_indices_to_cv"](folds, len(w))
    seen = np.zeros(len(w), dtype=int)
    for train, heldout in cv:
        train, heldout = np.asarray(train, dtype=int), np.asarray(heldout, dtype=int)
        if len(np.intersect1d(groups[train], groups[heldout])):
            raise ValueError("Patient leakage in matched estimator internal cross-fitting.")
        seen[heldout] += 1
    if not np.all(seen == 1):
        raise ValueError("Matched internal folds must evaluate every training row exactly once.")

    nuisance_params = dict(ns["FOREST_PARAMS"])
    tau_params = dict(ns["RLEARNER_TAU_PARAMS"])
    mode_columns = tuple(ns["MODE_IMPUTE_INDICES"])
    dr_regression = ns["_rf_regressor"](model_seed + 101, nuisance_params)
    # EconML DR augments X by the treatment dummy before fitting E[Y|X,T].
    dr_regression.set_params(mode_columns=mode_columns + (x_train.shape[1],))
    dr = DRLearner(
        model_propensity=ns["_rf_classifier"](model_seed + 202, nuisance_params),
        model_regression=dr_regression,
        model_final=ns["_rf_regressor"](model_seed + 303, tau_params),
        discrete_outcome=False, allow_missing=True,
        min_propensity=1e-6, cv=cv, random_state=model_seed,
    )
    dr.fit(y, w, X=x_train, groups=groups)
    tau_dr = _finite_effect(dr.effect(x_eval, T0=0, T1=1), len(x_eval), "DR-learner")

    # CF requires a multiple of four trees for subforests; 750 becomes 752.
    cf_trees = 4 * ((int(tau_params.get("n_estimators", 750)) + 3) // 4)
    cf = CausalForestDML(
        model_y=ns["_rf_regressor"](model_seed + 101, nuisance_params),
        model_t=ns["_rf_classifier"](model_seed + 202, nuisance_params),
        featurizer=TrainOnlyImputer(mode_columns=mode_columns),
        discrete_treatment=True, discrete_outcome=False,
        n_estimators=cf_trees,
        max_depth=tau_params.get("max_depth", 5),
        min_samples_leaf=tau_params.get("min_samples_leaf", 20),
        min_samples_split=tau_params.get("min_samples_split", 2),
        max_features=tau_params.get("max_features", "sqrt"),
        honest=True, subforest_size=4,
        cv=cv, random_state=model_seed + 303,
        n_jobs=int(tau_params.get("n_jobs", -1)),
    )
    # Only encode missingness here. Every cloned nuisance and the final
    # featurizer still learns its own medians/modes on its training data.
    cf_x_train = encode_missing_for_econml(x_train)
    cf_x_eval = encode_missing_for_econml(x_eval)
    cf.fit(y, w, X=cf_x_train, groups=groups)
    tau_cf = _finite_effect(cf.effect(cf_x_eval, T0=0, T1=1), len(x_eval), "Causal forest")

    return tau_dr, tau_cf
