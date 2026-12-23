"""Numerical and cohort-contract checks for fixed-group AIPW inference."""
from pathlib import Path
import sys
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))

import rt_aipw_inference as inference


class AIPWScoreTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(y=np.array([1, 0, 1, 0]), w=np.array([1, 1, 0, 0]),
                         e=np.array([.2, .8, .25, .5]), mu0=np.array([.1, .3, .4, .2]),
                         mu1=np.array([.7, .6, .8, .5]))

    def test_scores_have_the_correct_treated_minus_control_sign_and_residuals(self):
        np.testing.assert_allclose(inference.aipw_scores(**self.args), [2.1, -.45, -.4, .7], atol=1e-14)
        swapped = dict(y=self.args["y"], w=1-self.args["w"], e=1-self.args["e"],
                       mu0=self.args["mu1"], mu1=self.args["mu0"])
        np.testing.assert_allclose(inference.aipw_scores(**swapped), -inference.aipw_scores(**self.args))

    def test_supplied_propensity_is_not_clipped_and_inputs_are_not_mutated(self):
        original = {key: value.copy() for key, value in self.args.items()}
        changed = dict(self.args, e=np.array([.0001, .8, .25, .5]))
        self.assertAlmostEqual(inference.aipw_scores(**changed)[0], 3000.6)
        for key in self.args:
            np.testing.assert_array_equal(self.args[key], original[key])

    def test_nonbinary_nonfinite_misaligned_or_invalid_probabilities_fail(self):
        changes = [dict(y=[1, .2, 1, 0]), dict(w=[1, 2, 0, 0]), dict(e=[0, .8, .2, .5]),
                   dict(e=[1, .8, .2, .5]), dict(mu0=[-.01, .3, .4, .2]),
                   dict(mu1=[1.01, .6, .8, .5]), dict(mu0=[.1, np.nan, .4, .2]),
                   dict(e=np.array([[.2, .8, .25, .5]])), dict(w=[1, 1, 0]), dict(y=[])]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                inference.aipw_scores(**dict(self.args, **change))

    def test_double_robust_mean_with_either_correct_nuisance_branch(self):
        # Exact binary arm frequencies within two strata remove sampling noise:
        # effects are .7-.2=.5 and .3-.6=-.3, with equal stratum sizes.
        y, w, e, m0, m1 = [], [], [], [], []
        for propensity, p0, p1 in ((.2, .2, .7), (.8, .6, .3)):
            for arm in (0, 1):
                n = int(100 * (propensity if arm else 1-propensity) + .5)
                probability = p1 if arm else p0
                successes = round(n * probability)
                y.extend([1] * successes + [0] * (n-successes))
                w.extend([arm] * n)
                e.extend([propensity] * n)
                m0.extend([p0] * n)
                m1.extend([p1] * n)
        actual_e = inference.aipw_scores(y, w, e, np.full(200, .1), np.full(200, .4))
        actual_mu = inference.aipw_scores(y, w, np.full(200, .5), m0, m1)
        self.assertAlmostEqual(actual_e.mean(), .1)
        self.assertAlmostEqual(actual_mu.mean(), .1)


class ClusterInferenceTests(unittest.TestCase):
    def test_unequal_cluster_sizes_keep_the_stay_weighted_mean(self):
        scores = np.array([0., 2., 4., 9., 9., 9.])
        patients = np.array([0, 0, 1, 2, 2, 2])
        effect, se, lo, hi, count = inference._cluster_summary(scores, patients)
        mean = 33 / 6
        cluster_sums = np.array([2-2*mean, 4-mean, 27-3*mean])
        expected = np.sqrt(1.5 * np.sum(cluster_sums**2) / 36)
        self.assertEqual(count, 3)
        self.assertEqual(effect, mean)
        self.assertNotEqual(effect, np.mean([1., 4., 9.]))
        self.assertAlmostEqual(se, expected)
        self.assertAlmostEqual(lo, mean-inference.NORMAL_95*expected)
        self.assertAlmostEqual(hi, mean+inference.NORMAL_95*expected)

    def test_one_stay_per_patient_matches_sample_standard_error(self):
        scores = np.array([-.9, .3, .8, .2, -.4])
        _, se, _, _, _ = inference._cluster_summary(scores, np.arange(len(scores)))
        self.assertAlmostEqual(se, scores.std(ddof=1)/np.sqrt(len(scores)))

    def test_repeated_identical_stays_do_not_create_extra_independent_patients(self):
        patient_scores = np.array([-.3, -.1, .2, .8])
        single = inference._cluster_summary(patient_scores, np.arange(4))
        repeated = inference._cluster_summary(np.repeat(patient_scores, 3), np.repeat(np.arange(4), 3))
        np.testing.assert_allclose(single, repeated, atol=1e-14)

    def test_single_patient_has_no_estimable_interval(self):
        effect, se, lo, hi, count = inference._cluster_summary(np.arange(5.), np.zeros(5, int))
        self.assertEqual(effect, 2.)
        self.assertEqual(count, 1)
        self.assertTrue(np.isnan([se, lo, hi]).all())


class FixedGroupInferenceTests(unittest.TestCase):
    def setUp(self):
        self.tau = np.linspace(-.3, .4, 60)
        self.baseline = np.sin(np.arange(60) * .4)
        self.scores = dict(zip(inference.METHODS, (self.baseline, -2*self.tau, -self.tau)))
        self.treatment = np.arange(60) % 2
        self.patients = np.repeat(np.arange(30), 2)
        quartiles = [np.arange(start, start+15) for start in (45, 30, 15, 0)]
        self.reference = pd.DataFrame(dict(
            ate=[self.baseline[g].mean() for g in quartiles],
            se=[self.baseline[g].std(ddof=1)/np.sqrt(15) for g in quartiles], n=[15]*4))
        self.addCleanup(plt.close, "all")

    def summarize(self, **changes):
        kwargs = dict(ranking_tau=self.tau, scores_by_method=self.scores,
                      treatment=self.treatment, patient_ids=self.patients,
                      seed=1, reference_qdt=self.reference)
        kwargs.update(changes)
        return inference.summarize_fixed_groups(**kwargs)

    def test_identical_groups_preserve_opposing_effect_directions_and_reference_means(self):
        table, metadata = self.summarize()
        self.assertEqual(len(table), 36)
        self.assertEqual(table.method.unique().tolist(), list(inference.METHODS))
        for count in (3, 4, 5):
            size = 60 // count
            for method in inference.METHODS:
                frame = table.query("group_count == @count and method == @method")
                self.assertEqual(frame.group_rank.tolist(), list(range(1, count+1)))
                self.assertEqual(frame.n.tolist(), [size]*count)
                expected_indices = [np.arange(60-rank*size, 60-(rank-1)*size) for rank in range(1, count+1)]
                np.testing.assert_array_equal(frame.effect, [self.scores[method][g].mean() for g in expected_indices])
                for row, indices in zip(frame.itertuples(), expected_indices):
                    self.assertEqual(row.n_patients, len(np.unique(self.patients[indices])))
                    self.assertEqual(row.n_treated, int(self.treatment[indices].sum()))
                if method != inference.METHODS[0]:
                    self.assertTrue((np.diff(frame.effect) > 0).all())
        baseline = table.loc[(table.group_count == 4) & (table.method == inference.METHODS[0])]
        np.testing.assert_array_equal(baseline.effect, self.reference.ate)
        self.assertFalse(np.allclose(baseline.se, self.reference.se))
        self.assertTrue(metadata["four_group_reference_verified"])
        self.assertEqual(metadata["model_fits"], 0)
        self.assertFalse(metadata["grouping_changes"])
        self.assertIn("support-selection", metadata["uncertainty_scope"])

    def test_no_method_specific_filtering_or_wrong_reference_is_allowed(self):
        bad_scores = {key: value.copy() for key, value in self.scores.items()}
        bad_scores[inference.METHODS[1]][0] = np.nan
        missing = dict(self.scores)
        del missing[inference.METHODS[2]]
        patient_missing = self.patients.astype(float)
        patient_missing[0] = np.nan
        changes = (dict(scores_by_method=bad_scores), dict(scores_by_method=missing),
                   dict(patient_ids=patient_missing), dict(patient_ids=self.patients[:-1]),
                   dict(treatment=self.treatment[:-1]), dict(ranking_tau=np.full(60, np.nan)),
                   dict(reference_qdt=self.reference.iloc[::-1]), dict(seed=-1))
        for change in changes:
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                self.summarize(**change)

    def test_patient_relabeling_leaves_cluster_inference_unchanged(self):
        expected, metadata = self.summarize()
        actual, changed_metadata = self.summarize(patient_ids=np.array([f"patient-{i}" for i in self.patients]))
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(metadata["patient_cluster_partition_sha256"], changed_metadata["patient_cluster_partition_sha256"])

    def test_small_cluster_count_remains_missing_and_unbounded_intervals_are_not_clipped(self):
        table, _ = self.summarize(patient_ids=np.zeros(60, int))
        self.assertTrue(table.flag_insufficient_clusters.all())
        self.assertFalse(table.ci_available.any())
        self.assertTrue(table[["se", "ci_lo", "ci_hi"]].isna().all().all())
        scores = {key: value * 100 for key, value in self.scores.items()}
        extreme, _ = self.summarize(scores_by_method=scores, reference_qdt=None)
        self.assertTrue((extreme.ci_hi > 1).any())
        self.assertTrue((extreme.ci_lo < -1).any())

    def test_plot_uses_cluster_95_intervals_for_all_three_methods(self):
        table, _ = self.summarize()
        fig, axes = inference.plot_fixed_group_comparison(table, "Synthetic AIPW")
        for count, ax in zip((3, 4, 5), axes):
            self.assertEqual(len(ax.containers), 3)
            for method, offset, container in zip(inference.METHODS, (-.17, 0., .17), ax.containers):
                frame = table.query("group_count == @count and method == @method")
                points, _, bars = container.lines
                np.testing.assert_array_equal(points.get_ydata(), 100*frame.effect)
                expected = [[[rank+offset, 100*lo], [rank+offset, 100*hi]]
                            for rank, lo, hi in zip(frame.group_rank, frame.ci_lo, frame.ci_hi)]
                np.testing.assert_allclose(bars[0].get_segments(), expected, atol=1e-12)
        self.assertTrue(any("Pointwise 95%" in text.get_text() for text in fig.texts))

    def test_constant_ranker_is_not_presented_as_benefit_stratification(self):
        table, metadata = self.summarize(ranking_tau=np.zeros(60), reference_qdt=None)
        self.assertFalse(metadata["ranking_available"])
        _, axes = inference.plot_fixed_group_comparison(table, "Constant ranker")
        for ax in axes:
            self.assertFalse(ax.lines)
            self.assertFalse(ax.containers)
            self.assertTrue(any("Benefit ranking unavailable" in text.get_text() for text in ax.texts))


if __name__ == "__main__":
    unittest.main()
