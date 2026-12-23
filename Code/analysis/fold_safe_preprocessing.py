"""Train-only imputation for cloned nuisance and treatment-effect estimators.

Each estimator clone learns its own imputation statistics when ``fit`` is
called, so an inner or outer validation fold cannot influence them.
"""

import numpy as np
from joblib import parallel_backend
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted


MISSING_SENTINEL = -1e30


def _numeric_matrix(X):
    values = np.asarray(X, dtype=float)
    if values.ndim != 2:
        raise ValueError("X must be a two-dimensional numeric feature matrix.")
    if np.isinf(values).any():
        raise ValueError("X contains infinity; only NaN or the missing-value sentinel is supported.")
    return values


def encode_missing_for_econml(X):
    """Encode NaNs for EconML entry points that reject them before featurizing.

The downstream ``TrainOnlyImputer`` recognizes this reserved finite value.
The encoder learns no statistics and refuses a real value that would collide
with the sentinel. Apply it once to the original numeric matrix.
"""
    values = _numeric_matrix(X)
    if np.any(values == MISSING_SENTINEL):
        raise ValueError("X already contains the reserved missing-value sentinel (-1e30).")
    return np.where(np.isnan(values), MISSING_SENTINEL, values)


class TrainOnlyImputer(TransformerMixin, BaseEstimator):
    """Preserve every feature, imputing median or explicitly requested mode.

    ``mode_columns`` contains zero-based column indices. Empty training
    columns use zero, independent of any later validation data.
    """

    def __init__(self, mode_columns=()):
        self.mode_columns = mode_columns

    def fit(self, X, y=None):
        values = _numeric_matrix(X)
        if values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("Cannot fit an imputer to an empty feature matrix.")
        self.n_features_in_ = values.shape[1]
        mode_columns = set(self.mode_columns)
        if any(
            not isinstance(index, (int, np.integer))
            or not 0 <= index < self.n_features_in_
            for index in mode_columns
        ):
            raise ValueError("mode_columns must contain valid zero-based integer column indices.")
        statistics = np.zeros(self.n_features_in_, dtype=float)
        missing = np.isnan(values) | (values == MISSING_SENTINEL)
        for column in range(self.n_features_in_):
            observed = values[~missing[:, column], column]
            if not len(observed):
                continue
            if column in mode_columns:
                levels, counts = np.unique(observed, return_counts=True)
                statistics[column] = levels[np.argmax(counts)]
            else:
                statistics[column] = np.median(observed)
        self.statistics_ = statistics
        return self

    def transform(self, X):
        check_is_fitted(self, "statistics_")
        values = _numeric_matrix(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, received {values.shape[1]}."
            )
        missing = np.isnan(values) | (values == MISSING_SENTINEL)
        return np.where(missing, self.statistics_[None, :], values)


class ImputedRegressor(RegressorMixin, BaseEstimator):
    """Clone and fit a regressor together with its own train-only imputer."""

    def __init__(self, estimator, mode_columns=()):
        self.estimator = estimator
        self.mode_columns = mode_columns

    def fit(self, X, y, sample_weight=None):
        self.imputer_ = TrainOnlyImputer(mode_columns=self.mode_columns)
        imputed = self.imputer_.fit_transform(X)
        self.estimator_ = clone(self.estimator)
        fit_params = {} if sample_weight is None else {"sample_weight": sample_weight}
        self.estimator_.fit(imputed, y, **fit_params)
        self.n_features_in_ = self.imputer_.n_features_in_
        return self

    def predict(self, X):
        check_is_fitted(self, ["imputer_", "estimator_"])
        # RF prediction sums tree outputs in completion order when threaded.
        # Fix the accumulation order: tiny nuisance rounding differences can
        # change subsequent residual-based tree splits despite identical seeds.
        with parallel_backend("sequential"):
            return self.estimator_.predict(self.imputer_.transform(X))

    @property
    def feature_importances_(self):
        check_is_fitted(self, "estimator_")
        return self.estimator_.feature_importances_


class ImputedClassifier(ClassifierMixin, BaseEstimator):
    """Clone and fit a classifier together with its own train-only imputer."""

    def __init__(self, estimator, mode_columns=()):
        self.estimator = estimator
        self.mode_columns = mode_columns

    def fit(self, X, y, sample_weight=None):
        self.imputer_ = TrainOnlyImputer(mode_columns=self.mode_columns)
        imputed = self.imputer_.fit_transform(X)
        self.estimator_ = clone(self.estimator)
        fit_params = {} if sample_weight is None else {"sample_weight": sample_weight}
        self.estimator_.fit(imputed, y, **fit_params)
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = self.imputer_.n_features_in_
        return self

    def predict(self, X):
        check_is_fitted(self, ["imputer_", "estimator_"])
        with parallel_backend("sequential"):
            return self.estimator_.predict(self.imputer_.transform(X))

    def predict_proba(self, X):
        check_is_fitted(self, ["imputer_", "estimator_"])
        with parallel_backend("sequential"):
            return self.estimator_.predict_proba(self.imputer_.transform(X))

    @property
    def feature_importances_(self):
        check_is_fitted(self, "estimator_")
        return self.estimator_.feature_importances_
