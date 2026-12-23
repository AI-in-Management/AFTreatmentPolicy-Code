"""MIMIC T ranking must not use AUMC labels or fit external preprocessing."""
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))

import t_ranker
from fold_safe_preprocessing import TrainOnlyImputer
from t_learner import BinaryTLearner


class FeatureOnlyCohort(dict):
    """Raise if ranking reads any external cohort field other than features."""
    def __getitem__(self, key):
        if key not in ("feature_names", "raw_X"):
            raise AssertionError(f"External label or identifier access: {key}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key not in ("feature_names", "raw_X"):
            raise AssertionError(f"External label or identifier access: {key}")
        return super().get(key, default)


class MimicTRankerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(771)
        self.X = np.column_stack([
            np.arange(80), rng.normal(size=80), np.arange(80) % 3,
            np.where(np.arange(80) < 40, np.nan, np.arange(80)),
        ]).astype(float)
        self.X[::5, 1] = np.nan
        self.w = np.repeat([0, 1], 40)
        self.y = np.tile([0, 1, 1, 0], 20)
        self.external = self.X[[1, 4, 17, 25, 31, 43, 48, 59, 68, 77]].copy()
        self.names = ["age", "numeric", "category", "missing_in_control"]
        self.ns = dict(
            miiv=dict(raw_X=self.X, Y=self.y, W=self.w,
                      patient_ids=np.repeat(np.arange(40), 2), stay_ids=np.arange(80),
                      feature_names=self.names),
            aumc=FeatureOnlyCohort(
                feature_names=[self.names[i] for i in (2, 0, 3, 1)],
                raw_X=self.external[:, [2, 0, 3, 1]],
            ),
            X_aumc_mat=self.external,
            MODE_IMPUTE_INDICES=(2,), PROPENSITY_CALIBRATION_CV=2,
            FOREST_PARAMS=dict(n_estimators=11, n_jobs=2),
            RLEARNER_TAU_PARAMS=dict(n_estimators=11, n_jobs=2),
        )

    def fit(self):
        return t_ranker.fit_mimic_t_ranker(self.ns, outcome_key="Y", seed=7)

    def test_external_labels_not_read_and_mutation_cannot_change_predictions(self):
        result = self.fit()
        self.ns["aumc"].update(
            Y=np.full(10, np.nan), W=np.full(10, 99),
            patient_ids=None, stay_ids=None, unrelated_outcome=object(),
        )
        changed = self.fit()
        for key in ("tau", "mu0", "mu1"):
            np.testing.assert_array_equal(result[key], changed[key])
        self.assertEqual(result["input_sha256"], changed["input_sha256"])
        self.assertEqual(result["prediction_sha256"], changed["prediction_sha256"])
        self.assertFalse(result["external_labels_used"])
        np.testing.assert_array_equal(result["tau"], result["mu1"] - result["mu0"])
        self.assertEqual(result["ntrain"], 80)
        self.assertEqual(result["npatients"], 40)
        self.assertEqual(result["n_eval"], 10)
        self.assertEqual(result["arm_counts"], {0: 40, 1: 40})
        self.assertEqual(result["model_seed"], 40007)

    def test_external_features_cannot_change_training_parameters_or_fits(self):
        trained = []
        original_fit = BinaryTLearner.fit

        def record(model, X, y, w):
            original_fit(model, X, y, w)
            trained.append((X.copy(), y.copy(), w.copy(), model.predict(self.X),
                            model.outcome_model.get_params()))
            return model

        with mock.patch.object(BinaryTLearner, "fit", new=record):
            first = self.fit()
            self.external[:, 1] = 1e6
            self.ns["aumc"]["raw_X"] = self.external[:, [2, 0, 3, 1]]
            second = self.fit()
        self.assertEqual(len(trained), 2)
        for before, after in zip(trained[0][:4], trained[1][:4]):
            np.testing.assert_array_equal(before, after)
        for key in ("model__random_state", "model__max_depth", "model__min_samples_leaf",
                    "model__class_weight", "model__n_estimators"):
            self.assertEqual(trained[0][4][key], trained[1][4][key])
        self.assertEqual(first["params"], second["params"])
        self.assertEqual(first["train_input_sha256"], second["train_input_sha256"])
        self.assertNotEqual(first["evaluation_features_sha256"], second["evaluation_features_sha256"])
        self.assertNotEqual(first["input_sha256"], second["input_sha256"])

    def test_arm_models_fit_only_their_own_mimic_preprocessing(self):
        trained = []
        original_fit = BinaryTLearner.fit

        def record(model, X, y, w):
            result = original_fit(model, X, y, w)
            trained.append(model)
            return result

        with mock.patch.object(BinaryTLearner, "fit", new=record):
            result = self.fit()
        self.assertEqual(len(trained), 1)
        for arm in (0, 1):
            fitted = trained[0].models_[arm]
            expected = TrainOnlyImputer((2,)).fit(self.X[self.w == arm]).statistics_
            np.testing.assert_array_equal(fitted["impute"].statistics_, expected)
            model = fitted["model"]
            self.assertEqual(model.random_state, 40007)
            self.assertEqual(model.n_estimators, 11)
            self.assertEqual(model.max_depth, 5)
            self.assertEqual(model.min_samples_leaf, .05)
            self.assertIsNone(model.class_weight)
        self.assertEqual(result["fit_counts"], dict(t_learner=1, t_arm_models=2))
        self.assertFalse(result["params"]["tuning"])

    def test_single_class_arms_return_correct_probabilities(self):
        self.ns["miiv"]["Y"] = self.w.copy()
        result = self.fit()
        np.testing.assert_array_equal(result["mu0"], np.zeros(10))
        np.testing.assert_array_equal(result["mu1"], np.ones(10))
        np.testing.assert_array_equal(result["tau"], np.ones(10))
        self.ns["miiv"]["Y"] = 1 - self.w
        result = self.fit()
        np.testing.assert_array_equal(result["tau"], -np.ones(10))

    def test_invalid_training_ids_labels_and_arms_fail_before_fit(self):
        cases = [
            ("stay_ids", np.zeros(80)),
            ("patient_ids", np.full(80, np.nan)),
            ("Y", np.full(80, np.nan)),
            ("W", np.zeros(80)),
            ("feature_names", ["duplicate"] * 4),
        ]
        with mock.patch.object(BinaryTLearner, "fit", side_effect=AssertionError("No fit")) as fitting:
            for key, invalid in cases:
                old = self.ns["miiv"][key]
                self.ns["miiv"][key] = invalid
                try:
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        self.fit()
                finally:
                    self.ns["miiv"][key] = old
            fitting.assert_not_called()

    def test_external_schema_or_order_errors_fail_before_fit(self):
        with mock.patch.object(BinaryTLearner, "fit", side_effect=AssertionError("No fit")) as fitting:
            self.ns["X_aumc_mat"] = self.external[:, ::-1]
            with self.assertRaisesRegex(ValueError, "aligned"):
                self.fit()
            self.ns["X_aumc_mat"] = self.external
            self.ns["aumc"]["feature_names"] = ["unknown"] + self.names[1:]
            with self.assertRaisesRegex(ValueError, "schema"):
                self.fit()
            fitting.assert_not_called()


if __name__ == "__main__":
    unittest.main()
