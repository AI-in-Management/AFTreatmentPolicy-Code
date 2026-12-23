"""Regression checks for imputation inside cloned cross-validation estimators."""

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fold_safe_preprocessing import (
    MISSING_SENTINEL,
    ImputedClassifier,
    ImputedRegressor,
    TrainOnlyImputer,
    encode_missing_for_econml,
)


class TrainOnlyImputationTests(unittest.TestCase):
    def test_held_out_changes_cannot_change_training_statistics_or_predictions(self):
        X_train = np.array([[1., 0.], [3., 1.], [np.nan, 1.], [5., np.nan]])
        model = ImputedRegressor(
            RandomForestRegressor(n_estimators=10, random_state=1), mode_columns=(1,)
        ).fit(X_train, [1., 2., 3., 4.])
        statistics = model.imputer_.statistics_.copy()
        probe = np.array([[np.nan, np.nan]])
        prediction = model.predict(probe)
        model.predict(np.array([[1e12, 0.], [-1e12, np.nan], [np.nan, 1.]]))
        np.testing.assert_array_equal(model.imputer_.statistics_, statistics)
        np.testing.assert_array_equal(model.predict(probe), prediction)
        np.testing.assert_array_equal(statistics, [3., 1.])
        self.assertTrue(np.isnan(X_train[2, 0]))

    def test_all_missing_training_column_preserves_width_without_eval_statistics(self):
        X_train = np.array([[np.nan, 1.], [np.nan, 3.]])
        imputer = TrainOnlyImputer().fit(X_train)
        transformed = imputer.transform([[np.nan, np.nan], [99., 5.]])
        np.testing.assert_array_equal(transformed, [[0., 2.], [99., 5.]])
        self.assertEqual(transformed.shape[1], X_train.shape[1])

    def test_clone_and_nested_search_params_keep_estimators_independent(self):
        base = ImputedRegressor(RandomForestRegressor(n_estimators=5, random_state=1))
        copied = clone(base).set_params(estimator__min_samples_leaf=2)
        self.assertTrue(is_regressor(copied))
        self.assertEqual(base.estimator.min_samples_leaf, 1)
        self.assertEqual(copied.estimator.min_samples_leaf, 2)
        X = np.array([[np.nan], [1.], [2.], [3.], [8.], [10.]])
        # The deliberately extreme second validation half must not affect the
        # first clone's learned median (1.5 rather than the full-data median 3).
        copied.fit(X[:3], [0., 1., 2.])
        np.testing.assert_array_equal(copied.imputer_.statistics_, [1.5])
        search = RandomizedSearchCV(
            base, {"estimator__min_samples_leaf": [1, 2]}, n_iter=2, cv=2,
            scoring="neg_mean_squared_error", random_state=1,
        ).fit(X, np.arange(6.))
        self.assertTrue(np.isfinite(search.predict([[np.nan]])).all())
        self.assertEqual(search.best_estimator_.feature_importances_.shape, (1,))

    def test_sample_weights_reach_underlying_regression_fit(self):
        model = ImputedRegressor(DummyRegressor(strategy="mean")).fit(
            [[np.nan], [1.], [3.]], [0., 10., 20.], sample_weight=[8., 1., 1.]
        )
        np.testing.assert_allclose(model.predict([[np.nan]]), [3.])

    def test_classifier_supports_calibration_with_fold_specific_imputation(self):
        X = np.array([[np.nan], [0.], [1.], [2.], [3.], [4.], [5.], [1000.]])
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        wrapped = ImputedClassifier(RandomForestClassifier(n_estimators=10, random_state=1))
        self.assertTrue(is_classifier(wrapped))
        cv = [(np.arange(4), np.arange(4, 8)), (np.arange(4, 8), np.arange(4))]
        model = CalibratedClassifierCV(wrapped, method="sigmoid", cv=cv).fit(X, y)
        statistics = [cal.estimator.imputer_.statistics_[0] for cal in model.calibrated_classifiers_]
        np.testing.assert_allclose(statistics, [1., 4.5])
        probabilities = model.predict_proba([[np.nan], [2.]])
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
        fitted = clone(wrapped).fit(X, y, sample_weight=np.ones(len(y)))
        np.testing.assert_array_equal(fitted.classes_, [0, 1])
        self.assertEqual(fitted.n_features_in_, 1)
        self.assertEqual(fitted.feature_importances_.shape, (1,))

    def test_sentinel_roundtrip_and_invalid_input_rejection(self):
        raw = np.array([[1., np.nan], [3., np.nan]])
        encoded = encode_missing_for_econml(raw)
        self.assertTrue(np.isfinite(encoded).all())
        self.assertTrue(np.isnan(raw[0, 1]))
        expected = TrainOnlyImputer().fit_transform(raw)
        actual = TrainOnlyImputer().fit_transform(encoded)
        np.testing.assert_array_equal(actual, expected)
        for invalid in [[[np.inf]], [[-np.inf]], [[MISSING_SENTINEL]]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                encode_missing_for_econml(invalid)
        with self.assertRaises(ValueError):
            TrainOnlyImputer().fit([[np.inf]])


if __name__ == "__main__":
    unittest.main()
