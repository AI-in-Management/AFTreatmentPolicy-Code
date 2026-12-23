"""A T effect uses arm-specific TRAIN pipelines and outcome probabilities."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fold_safe_preprocessing import TrainOnlyImputer
from t_learner import BinaryTLearner, SearchConfig, T_CANDIDATES, T_COMPLEXITY, fit_t_candidates


class MeanProbabilityClassifier(ClassifierMixin, BaseEstimator):
    """A class-prediction call would fail even though probabilities are valid."""
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        self.rows_ = np.asarray(X).copy()
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        raise AssertionError("Class predictions must not be used for treatment effects.")

    def predict_proba(self, X):
        return np.tile([1-self.mean_, self.mean_], (len(X), 1))


class InvalidProbabilityClassifier(MeanProbabilityClassifier):
    def predict_proba(self, X):
        return np.tile([-0.2, 1.2], (len(X), 1))


def small_inputs():
    n = 40
    w = np.repeat([0, 1], n//2)
    X = np.column_stack([np.arange(n), np.r_[np.arange(20.), np.arange(100., 120.)],
                         np.r_[np.zeros(20), np.full(20, 4.)], np.arange(n) % 2]).astype(float)
    X[::5, 1] = np.nan
    X[:20, 3] = np.nan
    X[21::5, 2] = np.nan
    y = np.tile([0, 0, 0, 1], 10)
    bundle = dict(yr=y-.2, tr=w-.3, psi=np.full(n, 999.))
    return X, y, w, bundle


class BinaryTLearnerTests(unittest.TestCase):
    def test_effect_sign_probabilities_and_clone_independence(self):
        X = np.arange(16.).reshape(8, 2)
        w = np.repeat([0, 1], 4)
        y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
        original = MeanProbabilityClassifier()
        fitted = BinaryTLearner(original).fit(X, y, w)
        np.testing.assert_array_equal(fitted.predict(X), np.full(8, .5))
        np.testing.assert_array_equal(fitted.effect(X), fitted.predict(X))
        self.assertIs(fitted.outcome_model, original)
        self.assertFalse(hasattr(original, "mean_"))
        self.assertIsNot(fitted.model0_, fitted.model1_)
        np.testing.assert_array_equal(fitted.model0_.rows_, X[w == 0])
        np.testing.assert_array_equal(fitted.model1_.rows_, X[w == 1])
        self.assertEqual(fitted.arm_counts_, {0:4, 1:4})
        self.assertEqual(fitted.arm_outcome_counts_, {0:{0:3, 1:1}, 1:{0:1, 1:3}})
        reverse = BinaryTLearner(original).fit(X, y, 1-w)
        np.testing.assert_array_equal(reverse.predict(X), -fitted.predict(X))
        unfitted = clone(fitted)
        self.assertFalse(hasattr(unfitted, "models_"))
        with self.assertRaises(NotFittedError):
            unfitted.predict(X)

    def test_single_class_arms_keep_separate_preprocessing_and_probabilities(self):
        X = np.array([[1., np.nan], [3., 2.], [101., 10.], [103., np.nan]])
        w = np.array([0, 0, 1, 1])
        model = Pipeline([("impute", TrainOnlyImputer()), ("scale", StandardScaler()),
                          ("classifier", MeanProbabilityClassifier())])
        fitted = BinaryTLearner(model).fit(X, w, w)
        for arm in (0, 1):
            self.assertIsInstance(fitted.models_[arm].named_steps["classifier"], DummyClassifier)
        np.testing.assert_array_equal(fitted.model0_.named_steps["impute"].statistics_, [2., 2.])
        np.testing.assert_array_equal(fitted.model1_.named_steps["impute"].statistics_, [102., 10.])
        np.testing.assert_array_equal(fitted.effect(X), np.ones(4))
        # Both classes [0] and [1] are handled by probability column identity.
        np.testing.assert_array_equal(fitted.model0_.classes_, [0])
        np.testing.assert_array_equal(fitted.model1_.classes_, [1])
        partial = BinaryTLearner(MeanProbabilityClassifier()).fit(X, [1, 1, 0, 1], w)
        np.testing.assert_array_equal(partial.effect(X), np.full(4, -.5))

    def test_invalid_features_targets_and_missing_arm_rejected(self):
        X, y, w, _ = small_inputs()
        invalid_X = (np.ones(40), np.empty((0, 4)), np.empty((40, 0)), np.full((40, 4), np.inf),
                     np.full((40, 4), "not numeric"))
        for values in invalid_X:
            with self.subTest(features=np.asarray(values).shape), self.assertRaises(ValueError):
                BinaryTLearner(MeanProbabilityClassifier()).fit(values, y, w)
        for name, target in (("y", np.full(40, np.nan)), ("y", np.full(40, 2)), ("y", y[:, None]),
                             ("y", y[:-1]), ("w", np.full(40, np.inf)), ("w", w[:, None]),
                             ("w", np.zeros(40))):
            args = dict(X=X, y=y, w=w)
            args[name] = target
            with self.subTest(target=name), self.assertRaises(ValueError):
                BinaryTLearner(MeanProbabilityClassifier()).fit(**args)
        with self.assertRaisesRegex(TypeError, "predict_proba"):
            BinaryTLearner(DummyRegressor()).fit(X, y, w)
        fitted = BinaryTLearner(MeanProbabilityClassifier()).fit(X, y, w)
        with self.assertRaisesRegex(ValueError, "Expected 4 features"):
            fitted.predict(np.ones((3, 5)))
        with self.assertRaisesRegex(ValueError, "infinity"):
            fitted.effect(np.full((3, 4), np.inf))

    def test_invalid_probabilities_raise_instead_of_clipping_effects(self):
        X, y, w, _ = small_inputs()
        fitted = BinaryTLearner(InvalidProbabilityClassifier()).fit(X, y, w)
        with self.assertRaisesRegex(ValueError, "probabilities must lie"):
            fitted.predict(X)

    def test_refit_does_not_reuse_previous_arm_estimators(self):
        X, y, w, _ = small_inputs()
        fitted = BinaryTLearner(MeanProbabilityClassifier()).fit(X, y, w)
        previous = fitted.models_.copy()
        fitted.fit(X, 1-y, w)
        self.assertIsNot(fitted.model0_, previous[0])
        self.assertIsNot(fitted.model1_, previous[1])
        self.assertAlmostEqual(previous[0].mean_, .25)
        self.assertAlmostEqual(fitted.model0_.mean_, .75)


class TCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.w, cls.bundle = small_inputs()
        cls.config = SearchConfig(final_trees=8, n_jobs=2)
        cls.models = fit_t_candidates(cls.X, cls.y, cls.w, cls.bundle, (2, 3), cls.config)

    def test_fixed_menu_complexity_and_shared_constant(self):
        self.assertEqual(tuple(self.models), T_CANDIDATES)
        self.assertEqual(T_COMPLEXITY, {"T/constant":0, "T/logistic":1, "T/smooth":2, "T/baseline":3})
        expected = np.sum(self.bundle["yr"]*self.bundle["tr"])/np.sum(self.bundle["tr"]**2)
        np.testing.assert_array_equal(self.models["T/constant"].predict(self.X), np.full(len(self.X), expected))
        for name, depth, leaf, features in (("T/smooth", 3, .10, .5), ("T/baseline", 5, .05, "sqrt")):
            for arm in (0, 1):
                classifier = self.models[name].models_[arm].named_steps["model"]
                self.assertEqual(classifier.n_estimators, 8)
                self.assertEqual(classifier.max_depth, depth)
                self.assertEqual(classifier.min_samples_leaf, leaf)
                self.assertEqual(classifier.max_features, features)
                self.assertEqual(classifier.random_state, self.config.model_seed)
                self.assertEqual(classifier.n_jobs, 2)
                self.assertIsNone(classifier.class_weight)
        self.assertEqual(self.models["T/logistic"].model0_.named_steps["model"].C, 1.)

    def test_each_arm_fits_own_imputer_and_fixed_admission_encoding(self):
        for name in T_CANDIDATES[1:]:
            model = self.models[name]
            impute0, impute1 = [model.models_[arm].named_steps["impute"] for arm in (0, 1)]
            self.assertIsNot(impute0, impute1)
            self.assertEqual(impute0.statistics_[1], np.nanmedian(self.X[self.w == 0, 1]))
            self.assertEqual(impute1.statistics_[1], np.nanmedian(self.X[self.w == 1, 1]))
            self.assertEqual(impute0.statistics_[3], 0.)  # Entirely missing in control TRAIN.
            self.assertEqual(impute0.statistics_[2], 0.)
            self.assertEqual(impute1.statistics_[2], 4.)
            saved = [deepcopy(p.statistics_) for p in (impute0, impute1)]
            for arm in (0, 1):
                transform = model.models_[arm].named_steps["features"]
                np.testing.assert_array_equal(transform.named_transformers_["admission"].categories_[0], np.arange(5))
            extreme = self.X.copy()
            extreme[:, 1] = 1e6
            model.predict(extreme)
            np.testing.assert_array_equal(impute0.statistics_, saved[0])
            np.testing.assert_array_equal(impute1.statistics_, saved[1])
        logistic = self.models["T/logistic"]
        for arm in (0, 1):
            pipeline = logistic.models_[arm]
            imputed = pipeline.named_steps["impute"].transform(self.X[self.w == arm])
            scaler = pipeline.named_steps["features"].named_transformers_["numerical"]
            np.testing.assert_allclose(scaler.mean_, imputed[:, [0, 1, 3]].mean(axis=0))

    def test_deterministic_bounded_effects_and_no_input_mutation(self):
        before = [deepcopy(v) for v in (self.X, self.y, self.w, self.bundle)]
        again = fit_t_candidates(self.X, self.y, self.w, self.bundle, (2, 3), self.config)
        for name in T_CANDIDATES[1:]:
            effects = self.models[name].predict(self.X)
            np.testing.assert_array_equal(effects, again[name].effect(self.X))
            self.assertTrue(np.isfinite(effects).all())
            self.assertTrue(((effects >= -1) & (effects <= 1)).all())
        for value, saved in zip((self.X, self.y, self.w), before[:3]):
            np.testing.assert_array_equal(value, saved)
        for name in self.bundle:
            np.testing.assert_array_equal(self.bundle[name], before[3][name])

    def test_factory_input_contract_and_residual_alignment(self):
        invalid_modes = ((2, 2), (False,), (4,), (2.0,))
        for modes in invalid_modes:
            with self.assertRaisesRegex(ValueError, "Mode indices"):
                fit_t_candidates(self.X, self.y, self.w, self.bundle, modes, self.config)
        invalid = self.X.copy()
        invalid[0, 2] = 9
        with self.assertRaisesRegex(ValueError, "Admission"):
            fit_t_candidates(invalid, self.y, self.w, self.bundle, (2,), self.config)
        with self.assertRaisesRegex(ValueError, "column index 2"):
            fit_t_candidates(self.X[:, :2], self.y, self.w, self.bundle, (), self.config)
        for bundle in (dict(yr=self.y[:-1], tr=self.w), dict(yr=self.y, tr=np.full(40, np.nan)),
                       dict(yr=self.y, tr=np.zeros(40))):
            with self.assertRaises(ValueError):
                fit_t_candidates(self.X, self.y, self.w, bundle, (2,), self.config)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            fit_t_candidates(self.X, self.y, self.w, self.bundle, (2,), replace(self.config, final_trees=0))


if __name__ == "__main__":
    unittest.main()
