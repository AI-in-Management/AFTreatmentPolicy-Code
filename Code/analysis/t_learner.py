"""Separate binary-outcome T-learner; never fit preprocessing across arms.

The caller supplies one training block only. Each arm independently clones
and fits its complete outcome pipeline; the effect is P(Y=1|T=1,X) minus
P(Y=1|T=0,X), in probability-difference units, not percentage points.

The fixed RF leaf fractions (0.10 smooth / 0.05 baseline) are prespecified
relative to EACH arm's training size. They avoid importing an absolute leaf
size intended for the entire cohort into a much smaller treated arm. They
are not chosen using outcomes, validation results or model correlations.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

from joblib import parallel_backend
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from fold_safe_preprocessing import TrainOnlyImputer


T_CANDIDATES = ("T/constant", "T/logistic", "T/smooth", "T/baseline")
T_COMPLEXITY = {name: rank for rank, name in enumerate(T_CANDIDATES)}


ADMISSION_LEVELS = (0, 1, 2, 3, 4)


def _probability_prediction(model, X):
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(X), dtype=float)
        classes = np.asarray(model.classes_)
        if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
            raise ValueError("Classifier probability columns do not match classes_.")
        if not np.isin(classes, [0, 1]).all():
            raise ValueError("Expected binary classes 0 and/or 1.")
        positive = np.flatnonzero(classes == 1)
        prediction = probabilities[:, positive[0]] if len(positive) else np.zeros(len(probabilities))
    else:
        prediction = np.asarray(model.predict(X), dtype=float)
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    if len(prediction) != len(X) or not np.isfinite(prediction).all():
        raise ValueError("Candidate returned missing, non-finite, or misaligned probabilities.")
    if np.any((prediction < 0) | (prediction > 1)):
        raise ValueError("Candidate probabilities must lie in [0, 1].")
    return prediction


def _features(X, expected_width=None):
    try:
        values = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must contain numeric features, with NaN allowed for missing values.") from exc
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise ValueError("X must be a nonempty two-dimensional numeric feature matrix.")
    if np.isinf(values).any():
        raise ValueError("X contains infinity; only finite values or NaN are allowed.")
    if expected_width is not None and values.shape[1] != expected_width:
        raise ValueError(f"Expected {expected_width} features, received {values.shape[1]}.")
    return values


def _observed_binary(values, n, name):
    values = np.asarray(values)
    if values.ndim != 1 or len(values) != n:
        raise ValueError(f"{name} must be a one-dimensional array aligned with X.")
    if pd.isna(values).any() or not np.isin(values, [0, 1]).all():
        raise ValueError(f"{name} must contain observed binary 0/1 values.")
    return values.astype(int)


def _one_class_model(cloned_model, value):
    """Retain a supplied pipeline's arm-specific preprocessing for constants."""
    constant = DummyClassifier(strategy="constant", constant=int(value))
    if isinstance(cloned_model, Pipeline):
        cloned_model.set_params(**{cloned_model.steps[-1][0]: constant})
        return cloned_model
    return constant


class BinaryTLearner(RegressorMixin, BaseEstimator):
    """Two independently fitted binary classifiers, returning signed effects.

    ``outcome_model`` must expose ``predict_proba`` and sklearn cloning. Supply
    a Pipeline containing preprocessing so each clone learns its statistics
    from that arm's TRAIN rows only. Single-class arms use a constant binary
    classifier; Pipeline preprocessing is retained and fitted within the arm.
    No class balancing, resampling or post-hoc effect clipping is performed.
    """

    def __init__(self, outcome_model):
        self.outcome_model = outcome_model

    def fit(self, X, y, w):
        values = _features(X)
        target = _observed_binary(y, len(values), "y")
        treatment = _observed_binary(w, len(values), "w")
        if np.unique(treatment).size != 2:
            raise ValueError("Both treatment arms must occur in the supplied training block.")
        if not hasattr(self.outcome_model, "predict_proba"):
            raise TypeError("outcome_model must be a binary classifier exposing predict_proba, not class predictions alone.")
        models, arm_counts, outcome_counts = {}, {}, {}
        for arm in (0, 1):
            keep = treatment == arm
            arm_target = target[keep]
            model = clone(self.outcome_model)
            classes = np.unique(arm_target)
            if len(classes) == 1:
                model = _one_class_model(model, classes[0])
            # Each complete clone sees only its own arm's training rows.
            models[arm] = model.fit(values[keep], arm_target)
            arm_counts[arm] = int(keep.sum())
            outcome_counts[arm] = {value:int((arm_target == value).sum()) for value in (0, 1)}
        self.models_ = models
        self.model0_, self.model1_ = models[0], models[1]
        self.arm_counts_, self.arm_outcome_counts_ = arm_counts, outcome_counts
        self.n_features_in_ = values.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, ["models_", "n_features_in_"])
        values = _features(X, self.n_features_in_)
        # RF probability summation must use a fixed order, as in the existing
        # fold-safe wrappers. Training retains the configured parallelism.
        with parallel_backend("sequential"):
            mu0 = _probability_prediction(self.model0_, values)
            mu1 = _probability_prediction(self.model1_, values)
        return mu1 - mu0

    def effect(self, X):
        return self.predict(X)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags


def _outcome_pipeline(n_features, modes, classifier, scale):
    numerical = [index for index in range(n_features) if index != 2]
    features = ColumnTransformer([
        ("admission", OneHotEncoder(categories=[list(ADMISSION_LEVELS)], drop="first",
                                    handle_unknown="ignore", sparse_output=False), [2]),
        ("numerical", StandardScaler() if scale else "passthrough", numerical),
    ], remainder="drop", sparse_threshold=0)
    return Pipeline([
        ("impute", TrainOnlyImputer(mode_columns=modes)),
        ("features", features),
        ("model", classifier),
    ])


@dataclass(frozen=True)
class SearchConfig:
    model_seed: int = 1
    final_trees: int = 750
    n_jobs: int = 2


class ConstantCate:
    def __init__(self, value):
        self.value = float(value)

    def predict(self, X):
        return np.full(len(X), self.value)


def fit_t_candidates(X, y, w, bundle, modes, config):
    """Fit the four fixed T candidates on one supplied TRAIN block only.

    T/constant is exactly the shared training-derived R-loss reference, not
    the empirical T-learner arm difference, DR-ATE or a claim of a common true
    effect. All other candidates use actual outcome labels within each arm;
    they do not train on the bundle's DR pseudo-outcomes or treatment residuals.
    """
    values = _features(X)
    target, treatment = (_observed_binary(v, len(values), name) for v, name in ((y, "y"), (w, "w")))
    if np.unique(treatment).size != 2:
        raise ValueError("Both treatment arms must occur in the supplied training block.")
    if values.shape[1] < 3:
        raise ValueError("T candidates require the fixed admission feature at column index 2.")
    admission = values[:, 2]
    if not np.isin(admission[np.isfinite(admission)], ADMISSION_LEVELS).all():
        raise ValueError("Admission at column index 2 must contain codes 0..4 or NaN.")
    modes = tuple(modes)
    if (any(isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral)
            or not 0 <= index < values.shape[1] for index in modes) or len(set(modes)) != len(modes)):
        raise ValueError("Mode indices must be unique valid integer feature indices.")
    modes = tuple(sorted(set(modes) | {2}))
    if (isinstance(config.final_trees, (bool, np.bool_)) or not isinstance(config.final_trees, Integral)
            or config.final_trees < 1):
        raise ValueError("config.final_trees must be a positive integer.")
    yr, tr = [np.asarray(bundle[key], float) for key in ("yr", "tr")]
    if any(v.shape != (len(values),) or not np.isfinite(v).all() for v in (yr, tr)):
        raise ValueError("Shared-reference residuals must be finite and aligned with the training block.")
    denominator = np.sum(tr**2)
    if denominator <= 1e-12:
        raise ValueError("Insufficient treatment-residual variation for the shared constant reference.")
    constant = float(np.sum(yr * tr) / denominator)
    classifiers = {
        "T/logistic": LogisticRegression(C=1., penalty="l2", solver="lbfgs", max_iter=2000,
                                         tol=1e-6, class_weight=None, random_state=config.model_seed,
                                         n_jobs=config.n_jobs),
        "T/smooth": RandomForestClassifier(n_estimators=config.final_trees, max_depth=3,
                                             min_samples_leaf=.10, max_features=.5, class_weight=None,
                                             random_state=config.model_seed, n_jobs=config.n_jobs),
        "T/baseline": RandomForestClassifier(n_estimators=config.final_trees, max_depth=5,
                                               min_samples_leaf=.05, max_features="sqrt", class_weight=None,
                                               random_state=config.model_seed, n_jobs=config.n_jobs),
    }
    fitted = {"T/constant": ConstantCate(constant)}
    for name, classifier in classifiers.items():
        model = _outcome_pipeline(values.shape[1], modes, classifier, scale=name == "T/logistic")
        fitted[name] = BinaryTLearner(model).fit(values, target, treatment)
    return fitted
