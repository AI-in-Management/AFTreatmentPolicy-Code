"""Validate patient folds and inputs and specify parameters for external evaluation."""
import numpy as np
import pandas as pd


def _folds_checked(folds, groups, w):
    n = len(groups)
    if len(folds) < 2:
        raise ValueError("At least two patient-disjoint evaluation folds are required.")
    seen, checked = np.zeros(n, int), []
    for train, test in folds:
        parts = []
        for part in (train, test):
            part = np.asarray(part)
            if (part.ndim != 1 or part.dtype.kind not in "iu" or not len(part)
                    or len(np.unique(part)) != len(part) or part.min() < 0 or part.max() >= n):
                raise ValueError("Fold indices must be nonempty, unique, valid integer positions.")
            parts.append(part.astype(int, copy=True))
        train, test = parts
        if not np.array_equal(np.sort(train), np.setdiff1d(np.arange(n), test)):
            raise ValueError("Each training fold must be the exact complement of its evaluation fold.")
        if np.intersect1d(groups[train], groups[test]).size:
            raise ValueError("Patient overlap between model fitting and evaluation.")
        if np.unique(w[train]).size != 2:
            raise ValueError("Both treatments are required in every training fold.")
        seen[test] += 1
        checked.append((train, test))
    if not np.all(seen == 1):
        raise ValueError("Each AUMC row must receive exactly one held-out prediction.")
    return checked


def _arrays(X, y, w, groups):
    X, y, w, groups = np.asarray(X, float), np.asarray(y), np.asarray(w), np.asarray(groups)
    if (X.ndim != 2 or not len(X) or np.isinf(X).any()
            or any(v.ndim != 1 or len(v) != len(X) for v in (y, w, groups))):
        raise ValueError("AUMC features, outcomes, treatments and patients must be aligned.")
    if pd.isna(groups).any() or not np.isin(y, (0, 1)).all() or not np.isin(w, (0, 1)).all():
        raise ValueError("Observed binary labels and patient identifiers are required.")
    return X, y.astype(int), w.astype(int), groups


def _parameters(ns, seed):
    return dict(seed=int(seed), nuisance_params=dict(ns["FOREST_PARAMS"]),
                r_tau_params=dict(ns["RLEARNER_TAU_PARAMS"]),
                mode_indices=[int(i) for i in ns["MODE_IMPUTE_INDICES"]],
                r_inner_cv_max=int(ns.get("PROPENSITY_CALIBRATION_CV", 5)),
                t_params=dict(n_estimators=int(ns["FOREST_PARAMS"]["n_estimators"]),
                              max_depth=5, min_samples_leaf=0.05, max_features="sqrt",
                              class_weight=None, n_jobs=int(ns["FOREST_PARAMS"].get("n_jobs", 2))))
