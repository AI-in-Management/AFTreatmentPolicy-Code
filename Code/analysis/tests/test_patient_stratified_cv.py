"""Behavioral regression checks for the patient/class mapping during shuffle."""

from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
from sklearn import config_context
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from patient_stratified_cv import PatientStratifiedGroupKFold


def balanced_pure_groups():
    groups = np.repeat(np.arange(24), 2)
    y = np.repeat(np.r_[np.zeros(12, dtype=int), np.ones(12, dtype=int)], 2)
    return np.zeros((len(y), 2)), y, groups


def patient_assignment(folds, groups):
    return {int(patient): fold for fold, (_, test) in enumerate(folds) for patient in np.unique(groups[test])}


class PatientStratifiedCVTests(unittest.TestCase):
    def test_published_group_mapping_regression(self):
        y = np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1])
        groups = np.array([1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 5, 5, 6, 6, 7, 7, 8, 8])
        folds = list(PatientStratifiedGroupKFold(3, shuffle=True, random_state=42).split(None, y, groups))
        self.assertEqual([np.bincount(y[test], minlength=2).tolist() for _, test in folds], [[4, 2]] * 3)

    def test_four_joint_treatment_outcome_classes_are_balanced_when_feasible(self):
        groups = np.repeat(np.arange(32), 2)
        y = np.repeat(np.tile(np.arange(4), 8), 2)
        folds = list(PatientStratifiedGroupKFold(4, shuffle=True, random_state=101).split(None, y, groups))
        self.assertEqual([np.bincount(y[test], minlength=4).tolist() for _, test in folds], [[4, 4, 4, 4]] * 4)

    def test_balanced_group_classes_and_safe_public_composition(self):
        X, y, groups = balanced_pure_groups()
        splitter = PatientStratifiedGroupKFold(4, shuffle=True, random_state=1)
        folds = list(splitter.split(X, y, groups))
        self.assertEqual([np.bincount(y[test], minlength=2).tolist() for _, test in folds], [[6, 6]] * 4)
        codes = np.random.RandomState(1).permutation(24)[groups]
        reference = list(StratifiedGroupKFold(4, shuffle=False).split(X, y, codes))
        for (train, test), (other_train, other_test) in zip(folds, reference):
            np.testing.assert_array_equal(train, other_train)
            np.testing.assert_array_equal(test, other_test)

    def test_row_permutation_invariance_for_repeated_mixed_patients(self):
        rng = np.random.RandomState(73)
        groups = np.repeat(np.arange(36), rng.randint(1, 5, 36))
        y = rng.randint(0, 4, len(groups))
        X = rng.normal(size=(len(y), 3))
        X[::3, 0] = np.nan
        cv = PatientStratifiedGroupKFold(3, shuffle=True, random_state=101)
        original = list(cv.split(X, y, groups))
        permutation = rng.permutation(len(y))
        reordered = list(cv.split(X[permutation], y[permutation], groups[permutation]))
        self.assertEqual(patient_assignment(original, groups), patient_assignment(reordered, groups[permutation]))
        counts = np.zeros(len(y), int)
        for train, test in original:
            self.assertFalse(np.intersect1d(groups[train], groups[test]).size)
            counts[test] += 1
        np.testing.assert_array_equal(counts, np.ones(len(y), int))

    def test_determinism_clone_and_no_randomstate_mutation(self):
        X, y, groups = balanced_pure_groups()
        rng = np.random.RandomState(12)
        state = rng.get_state()
        cv = PatientStratifiedGroupKFold(4, shuffle=True, random_state=rng)
        first = list(cv.split(X, y, groups))
        second = list(cv.split(X, y, groups))
        copied = list(clone(cv).split(X, y, groups))
        self.assertEqual(cv.get_n_splits(), 4)
        np.testing.assert_array_equal(state[1], rng.get_state()[1])
        self.assertEqual(state[2:], rng.get_state()[2:])
        for reference, again, cloned in zip(first, second, copied):
            for left, right, copy in zip(reference, again, cloned):
                np.testing.assert_array_equal(left, right)
                np.testing.assert_array_equal(left, copy)
        before = np.random.get_state()
        list(PatientStratifiedGroupKFold(4, shuffle=True, random_state=None).split(X, y, groups))
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_shuffle_false_and_sklearn_cv_compatibility(self):
        X, y, groups = balanced_pure_groups()
        X[:, 0] = y
        cv = PatientStratifiedGroupKFold(4, shuffle=False)
        expected = list(StratifiedGroupKFold(4, shuffle=False).split(X, y, groups))
        for actual, reference in zip(cv.split(X, y, groups), expected):
            np.testing.assert_array_equal(actual[1], reference[1])
        scores = cross_val_score(LogisticRegression(), X, y, groups=groups, cv=cv)
        self.assertEqual(len(scores), 4)
        self.assertTrue(np.isfinite(scores).all())
        with config_context(enable_metadata_routing=True):
            routed = cross_val_score(LogisticRegression(), X, y, params={"groups": groups}, cv=cv)
        np.testing.assert_array_equal(routed, scores)

    def test_invalid_inputs_and_missing_training_classes_fail_explicitly(self):
        X, y, groups = balanced_pure_groups()
        invalid = [
            (PatientStratifiedGroupKFold(1), X, y, groups),
            (PatientStratifiedGroupKFold(True), X, y, groups),
            (PatientStratifiedGroupKFold(4, shuffle="yes"), X, y, groups),
            (PatientStratifiedGroupKFold(4), X, np.zeros(len(y)), groups),
            (PatientStratifiedGroupKFold(4), X, np.arange(len(y)) / 7, groups),
            (PatientStratifiedGroupKFold(4), X, y, np.zeros(len(y))),
            (PatientStratifiedGroupKFold(4), X, y, None),
            (PatientStratifiedGroupKFold(4), X[:-1], y, groups),
            (PatientStratifiedGroupKFold(4), X, y, np.where(groups == 0, np.nan, groups)),
        ]
        for cv, features, target, patients in invalid:
            with self.subTest(params=cv.get_params()), self.assertRaises(ValueError):
                list(cv.split(features, target, patients))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaisesRegex(ValueError, "training fold"):
                list(PatientStratifiedGroupKFold(2).split(np.zeros((6, 1)), [0, 0, 0, 0, 1, 1], [1, 1, 2, 2, 3, 3]))


if __name__ == "__main__":
    unittest.main()
