import sys
import unittest
from pathlib import Path

import numpy as np

ANALYSIS_DIR = Path(__file__).resolve().parents[1]
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from evaluation_checks import (
    assess_cate_ranking,
    patient_cluster_mean_ci,
    treatment_support_summary,
)


class EvaluationCheckTests(unittest.TestCase):
    def test_mean_resamples_whole_patients_preserving_stay_weighting(self):
        # The row/stay mean is 1/4; the mean of the two patient means is 1/2.
        values = np.array([0.0, 0.0, 0.0, 1.0])
        groups = np.array(["a", "a", "a", "b"])
        result = patient_cluster_mean_ci(values, groups, n_boot=2000, seed=2)
        self.assertEqual(result["mean"], 0.25)
        self.assertEqual(result["n_patients"], 2)
        self.assertEqual((result["lo"], result["hi"]), (0.0, 1.0))
        # Reproduce resampling explicitly by copying each patient's whole block.
        rng = np.random.default_rng(7)
        expected = []
        blocks = [values[:3], values[3:]]
        for _ in range(151):
            expected.append(np.concatenate([blocks[i] for i in rng.integers(0, 2, 2)]).mean())
        actual = patient_cluster_mean_ci(values, groups, n_boot=151, seed=7)
        np.testing.assert_allclose([actual["lo"], actual["hi"]], np.percentile(expected, [2.5, 97.5]))

    def test_finite_filter_preserves_patient_alignment(self):
        result = patient_cluster_mean_ci([1, np.nan, 3, 5], ["a", "x", "a", "b"], n_boot=100)
        self.assertEqual(result["n_stays"], 3)
        self.assertEqual(result["n_patients"], 2)
        self.assertEqual(result["n_dropped"], 1)
        self.assertEqual(result["mean"], 3)
        with self.assertRaises(ValueError):
            patient_cluster_mean_ci([1, 2], ["a"])
        with self.assertRaises(ValueError):
            patient_cluster_mean_ci([1, 2], ["a", None])

    def test_support_summary_does_not_merge_treatment_arms_or_duplicate_stays(self):
        table = treatment_support_summary([0, 0, 1, 1, 1], [0, 1, 0, 1, np.nan], [1, 1, 2, 3, 4])
        self.assertEqual(table["n_stays"].tolist(), [2, 2])
        self.assertEqual(table["n_patients"].tolist(), [1, 2])
        self.assertEqual(table["outcome_1"].tolist(), [1, 1])
        self.assertEqual(table.attrs["n_dropped"], 1)
        with self.assertRaises(ValueError):
            treatment_support_summary([0, 2], [0, 1], [1, 2])

    def test_known_heterogeneity_with_zero_average_is_detected(self):
        patient_tau = np.linspace(-0.3, 0.3, 160)
        groups = np.repeat(np.arange(160), 2)
        tau = np.repeat(patient_tau, 2)
        score = 1.8 * tau  # Zero ATE, but strong, exactly calibrated ranking.
        result = assess_cate_ranking(tau, score, groups, n_boot=300, seed=8)
        self.assertAlmostEqual(result["mean_score"], 0.0)
        self.assertAlmostEqual(result["slope"], 1.8)
        self.assertAlmostEqual(result["slope_ci_lo"], 1.8)
        self.assertAlmostEqual(result["slope_ci_hi"], 1.8)
        self.assertGreater(result["high_low_ci_lo"], 0)
        self.assertIn("full-pipeline", result["uncertainty"])

    def test_no_heterogeneity_has_no_ranking_signal(self):
        tau = np.repeat(np.linspace(-0.4, 0.4, 100), 2)
        # Balanced within-patient score noise, independent of the model ranking.
        score = np.tile([-0.7, 0.7], 100)
        result = assess_cate_ranking(tau, score, np.repeat(np.arange(100), 2), n_boot=250)
        self.assertAlmostEqual(result["slope"], 0)
        self.assertAlmostEqual(result["high_low_difference"], 0)
        self.assertAlmostEqual(result["slope_ci_lo"], 0)
        self.assertAlmostEqual(result["slope_ci_hi"], 0)

    def test_noisy_independent_scores_do_not_validate_arbitrary_ranks(self):
        rng = np.random.default_rng(41)
        tau = np.repeat(rng.normal(0, 0.15, 240), 3)
        score = np.repeat(rng.normal(0, 1, 240), 3) + rng.normal(0, 0.1, 720)
        result = assess_cate_ranking(
            tau, score, np.repeat(np.arange(240), 3), n_boot=400, seed=12
        )
        self.assertLess(result["slope_ci_lo"], 0)
        self.assertGreater(result["slope_ci_hi"], 0)
        self.assertLess(result["high_low_ci_lo"], 0)
        self.assertGreater(result["high_low_ci_hi"], 0)

    def test_constant_predictions_and_single_patient_are_not_validated(self):
        constant = assess_cate_ranking([0, 0, 0], [1, 0, -1], [1, 2, 3])
        self.assertEqual(constant["status"], "constant_predictions")
        self.assertTrue(np.isnan(constant["slope"]))
        single = patient_cluster_mean_ci([0, 1], [7, 7])
        self.assertEqual(single["status"], "insufficient_patients")
        self.assertTrue(np.isnan(single["lo"]))


if __name__ == "__main__":
    unittest.main()
