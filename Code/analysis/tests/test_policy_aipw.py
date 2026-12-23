"""Independent checks of policy means, paired inference and plotting units."""
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from policy_aipw import POLICIES, plot_aipw_policy, summarize_aipw_policy


class FixedPolicyAipwTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(
            ranking_tau=np.arange(8.), w=np.array([1, 0, 0, 0, 0, 0, 0, 1]),
            patient_ids=np.array(["p9", "p9", "x", "k", "k", "k", "m", "m"]),
            score0=np.array([.1, .2, -.4, .1, .3, .8, .2, .6]),
            score1=np.array([.5, .1, .7, .5, .6, .9, .8, 1.2]),
            practice=np.array([1, 0, 0, 0, 0, 1, 0, 1]),
            outcome_name="Hemodynamic control", unit="%", scale=100,
        )
        self.addCleanup(plt.close, "all")

    def test_values_and_paired_cluster_variance_match_manual_calculation(self):
        table, metadata = summarize_aipw_policy(**self.args)
        # Eight stays, two treated: the fixed rule assigns the highest two scores.
        personalized = np.r_[self.args["score0"][:6], self.args["score1"][6:]]
        random = .25 * self.args["score1"] + .75 * self.args["score0"]
        expected = [personalized, random, self.args["practice"],
                    personalized - self.args["practice"], personalized - random]
        clusters = ([0, 1], [2], [3, 4, 5], [6, 7])
        for row, vector in zip(table.itertuples(), expected):
            mean = vector.mean()
            influence = np.array([(vector[list(ids)] - mean).sum() for ids in clusters])
            se = np.sqrt((4 / 3) * np.square(influence).sum() / 8**2)
            np.testing.assert_allclose([row.estimate, row.se, row.ci_lo, row.ci_hi],
                                       [mean, se, mean - 1.959963984540054 * se,
                                        mean + 1.959963984540054 * se], atol=1e-14)
            self.assertEqual(row.n_patients, 4)
        self.assertEqual(metadata["random_treatment_fraction"], .25)
        self.assertNotAlmostEqual(table.se.iloc[3], np.hypot(table.se.iloc[0], table.se.iloc[2]))
        self.assertEqual(table.policy.tolist(), list(POLICIES))

    def test_repeated_stays_in_same_patients_do_not_create_false_precision(self):
        table, _ = summarize_aipw_policy(**self.args)
        changed = {key: np.repeat(value, 3) if isinstance(value, np.ndarray) else value
                   for key, value in self.args.items()}
        repeated, _ = summarize_aipw_policy(**changed)
        np.testing.assert_allclose(table[["estimate", "se", "ci_lo", "ci_hi"]],
                                   repeated[["estimate", "se", "ci_lo", "ci_hi"]], atol=1e-14)

    def test_ties_reduce_capacity_and_random_comparator_matches_achieved_rate(self):
        args = dict(self.args, ranking_tau=np.array([0, 1, 2, 2, 2, 2, 2, 3]))
        table, metadata = summarize_aipw_policy(**args)
        self.assertEqual(metadata["observed_treatment_fraction"], .25)
        self.assertEqual(metadata["random_treatment_fraction"], .125)
        expected = (.125 * args["score1"] + .875 * args["score0"]).mean()
        self.assertAlmostEqual(table.estimate.iloc[1], expected)
        _, changed = summarize_aipw_policy(**dict(args, practice=1 - args["practice"]))
        self.assertEqual(metadata["threshold"], changed["threshold"])

    def test_continuous_scores_preserve_hours_and_are_never_clipped(self):
        args = dict(self.args, unit="h", scale=1, outcome_name="Restoration time gain")
        for name in ("score0", "score1", "practice"):
            args[name] = 17 * args[name]
        binary, _ = summarize_aipw_policy(**self.args)
        hours, metadata = summarize_aipw_policy(**args)
        np.testing.assert_allclose(hours[["estimate", "se", "ci_lo", "ci_hi"]],
                                   17 * binary[["estimate", "se", "ci_lo", "ci_hi"]])
        self.assertTrue((hours.ci_lo < 0).any())
        self.assertFalse(metadata["confidence_limits_clipped"])
        fig, axes = plot_aipw_policy(hours, "Restoration", unit="h", scale=1)
        fig.canvas.draw()
        self.assertIn("h", axes[0].get_ylabel())

    def test_missing_clusters_or_misaligned_scores_fail_without_dropping_rows(self):
        for change in (dict(patient_ids=["a"] * 7 + [None]), dict(score0=[0] * 7),
                       dict(score1=[0] * 7 + [np.nan]), dict(w=[0] * 8), dict(scale=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize_aipw_policy(**dict(self.args, **change))
        one, _ = summarize_aipw_policy(**dict(self.args, patient_ids=["same"] * 8))
        self.assertFalse(one.ci_available.any())
        self.assertTrue(one.se.isna().all())

    def test_plot_units_must_match_table_and_display_scaling_is_once_only(self):
        table, _ = summarize_aipw_policy(**self.args)
        fig, axes = plot_aipw_policy(table, "Control", unit="%", scale=100)
        first_point = axes[0].containers[0].lines[0].get_ydata()[0]
        self.assertAlmostEqual(first_point, 100 * table.estimate.iloc[0])
        self.assertIn("percentage points", axes[1].get_ylabel())
        with self.assertRaises(ValueError):
            plot_aipw_policy(table, "Control", unit="h", scale=1)
        fig.canvas.draw()


if __name__ == "__main__":
    unittest.main()
