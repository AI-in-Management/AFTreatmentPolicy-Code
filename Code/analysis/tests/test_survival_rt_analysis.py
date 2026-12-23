"""Analytical checks for censored time-gain learning and honest nested folds."""
from dataclasses import replace
from pathlib import Path
import io
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from scipy.optimize import check_grad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from survival_rt_analysis import (
    BASE_FEATURES, _read_cohort,
    CensorForestProcess, RidgeCensorCox, SurvivalRTConfig, _censor, _censor_oof, _folds,
    arm_aipw_scores, ipcw_time_gain,
)


class CohortEligibilityTests(unittest.TestCase):
    def test_unrestricted_survival_retains_low_boundary_and_missing_heart_rate(self):
        frame = pd.DataFrame(1.0, index=range(4), columns=list(BASE_FEATURES))
        frame["hr"] = [80., 110., 145., np.nan]
        frame["adm"] = ""
        frame["stay_id"] = frame["patient_id"] = ["A","B","C","D"]
        frame["hemo_control"] = [2.,3.,4.,5.]
        frame["hemo_control_event"] = frame["treated"] = [0,1,1,0]
        with mock.patch("survival_rt_analysis.pd.read_csv", side_effect=lambda *a, **k: frame.copy()):
            restricted = _read_cohort("test.csv", SurvivalRTConfig())
            unrestricted = _read_cohort("test.csv", SurvivalRTConfig(), restrict_baseline_hr=False)
        np.testing.assert_array_equal(restricted["ids"], ["C"])
        np.testing.assert_array_equal(unrestricted["ids"], frame["stay_id"])
        np.testing.assert_array_equal(unrestricted["x"][:,list(BASE_FEATURES).index("hr")], frame["hr"])


def test_ipcw_time_gain_preserves_censoring_and_unbounded_pseudotarget():
    z = ipcw_time_gain([2, 2, 17, 17], [1, 0, 1, 0], [.5, .5, 1, 1])
    np.testing.assert_array_equal(z, [30, 0, 0, 0])
    np.testing.assert_array_equal(ipcw_time_gain([2, 8], [1, 1], [1, 1]), [15, 9])


def test_ipcw_positivity_fails_instead_of_truncating():
    with unittest.TestCase().assertRaisesRegex(ValueError, "positivity"):
        ipcw_time_gain([1], [1], [.049])
    assert ipcw_time_gain([1], [0], [.001])[0] == 0


def test_inverse_censor_identity_in_enumerated_population():
    # Four equally weighted subjects have event times 2,2,8,8. Exactly half
    # of each identical-time pair is independently observed (G=.5).
    z = ipcw_time_gain([2, 1, 8, 1], [1, 0, 1, 0], [.5] * 4)
    assert z.mean() == np.mean(17 - np.array([2, 2, 8, 8]))


def test_cox_partial_likelihood_gradient_with_ties():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(8, 3))
    # Descending observed times: 8,7,6,6,5,4,4,1.
    event = np.array([False, True, False, True, False, True, True, False])
    ends, counts = np.array([6, 3, 1]), np.array([2, 1, 1])
    f = lambda b: RidgeCensorCox.objective(b, x, event, ends, counts)[0]
    g = lambda b: RidgeCensorCox.objective(b, x, event, ends, counts)[1]
    assert check_grad(f, g, np.array([.1, -.2, .3])) < 1e-6


def test_cox_no_early_censor_is_exactly_one_even_with_horizon_censoring():
    x = np.arange(12.).reshape(6, 2)
    model = RidgeCensorCox().fit(x, [2, 4, 6, 8, 17, 17], [1, 1, 1, 1, 0, 0], [0, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(model.predict_left(x, [0, 1, 0, 1, 0, 1], [1, 2, 3, 8, 16, 17]), np.ones(6))


def test_cox_breslow_baseline_and_left_limit_ties():
    # Two censor events at time2 among4 at risk; one at time4 among2 at risk.
    x = np.zeros((4, 1))
    model = RidgeCensorCox().fit(x, [2, 2, 4, 6], [0, 0, 0, 1], [0, 0, 0, 0])
    predicted = model.predict_left(x, [0, 0, 0, 0], [2, 3, 4, 5])
    np.testing.assert_allclose(predicted, [1, np.exp(-.5), np.exp(-.5), np.exp(-1)])


def test_cox_predictions_do_not_use_prediction_outcomes():
    x = np.arange(20.).reshape(10, 2)
    model = RidgeCensorCox().fit(x, np.arange(1., 11.), [0, 1] * 5, [0, 1] * 5)
    first = model.predict_left([[10, 11], [2, 3]], [0, 1], [5, 5])
    assert np.isfinite(first).all() and np.all((first > 0) & (first <= 1))
    np.testing.assert_allclose(first, model.predict_left([[10, 11], [2, 3]], [0, 1], [5, 5]))


def _data():
    rng = np.random.default_rng(2)
    return dict(x=rng.normal(size=(60, 3)), time=rng.uniform(1, 16, 60),
                event=np.ones(60), w=np.tile([0, 1], 30),
                patients=np.repeat(np.arange(30).astype(str), 2), ids=np.arange(60).astype(str))


def test_all_censor_folds_are_patient_disjoint_and_use_heldout_targets():
    data, audit, censor_audit = _data(), [], []
    config = SurvivalRTConfig()
    z, g, _ = _censor_oof(data, config, 1, audit, censor_audit, "test")
    np.testing.assert_allclose(g, 1)
    np.testing.assert_allclose(z, 17 - data["time"])
    assert len(audit) == 3 and all(row["patient_overlap"] == 0 for row in audit + censor_audit)
    for train, test in _folds(data, config, 1, [], "test"):
        assert not set(data["patients"][train]) & set(data["patients"][test])
    with unittest.TestCase().assertRaisesRegex(ValueError, "overlap"):
        _censor(data, data, config, [], "leak")


def test_arm_aipw_time_gain_contrast_and_randomized_identity():
    # Balanced randomized treatment with outcomes4 (untreated) and7 (treated)
    # gives gain contrast+3 even when both fitted arm means are incorrect.
    arm0, arm1 = arm_aipw_scores([4, 7, 4, 7], [0, 1, 0, 1], [.5] * 4, [1] * 4, [2] * 4)
    assert arm0.mean() == 4 and arm1.mean() == 7
    assert np.mean(arm1 - arm0) == 3
    # With correct conditional arm outcomes, residuals vanish for arbitrarye.
    a0, a1 = arm_aipw_scores([4, 7], [0, 1], [.2, .8], [4, 4], [7, 7])
    np.testing.assert_allclose(a1 - a0, 3)


def test_grf_backend_left_limits_horizon_censoring_and_patient_guard():
    backend = CensorForestProcess()
    try:
        job = dict(action="fit", x=np.zeros((40, 2)).tolist(), x_test=np.zeros((4, 2)).tolist(),
                   time=np.tile([2, 2, 4, 6], 10).tolist(), event=np.tile([0, 1, 0, 1], 10).tolist(),
                   test_time=[2, 2.1, 4, 4.1], patients=[str(i) for i in range(40)],
                   test_patients=["a", "b", "c", "d"], horizon=17, trees=100,
                   min_node_size=5, seed=1, threads=2)
        result = backend.request(job)["result"]
        g = np.asarray(result["g"])
        assert g[0] == 1 and 1 > g[1] == g[2] > g[3] > 0
        administrative = dict(job, time=[17] * 40, event=[0] * 40)
        np.testing.assert_array_equal(backend.request(administrative)["result"]["g"], np.ones(4))
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "overlap"):
            backend.request(dict(job, test_patients=["0", "b", "c", "d"]))
    finally:
        backend.close()


def _fake_process(exited=False):
    process = mock.Mock()
    process.stdin, process.stdout, process.stderr = io.StringIO(), io.StringIO(), None
    process.poll.return_value = 0 if exited else None
    return process


def test_censor_process_closes_pipes_and_is_idempotent():
    process = _fake_process()
    backend = CensorForestProcess.__new__(CensorForestProcess)
    backend.process, backend._closed = process, False
    backend.close()
    backend.close()
    assert process.stdin.closed and process.stdout.closed
    process.wait.assert_called_once_with(timeout=10)


def test_censor_process_closes_pipes_after_child_already_exited():
    process = _fake_process(exited=True)
    backend = CensorForestProcess.__new__(CensorForestProcess)
    backend.process, backend._closed = process, False
    backend.close()
    assert process.stdin.closed and process.stdout.closed
    process.wait.assert_not_called()


def test_censor_process_initialization_failure_reaps_child_and_closes_pipes():
    process = _fake_process()
    with mock.patch("survival_rt_analysis.subprocess.Popen", return_value=process), \
            mock.patch.object(CensorForestProcess, "request", side_effect=RuntimeError("version failed")):
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "version failed"):
            CensorForestProcess()
    assert process.stdin.closed and process.stdout.closed
    process.wait.assert_called_once_with(timeout=10)


class TestSurvivalRT(unittest.TestCase):
    """Expose the analytical checks through the project's unittest runner."""


for _name, _test in list(globals().items()):
    if _name.startswith("test_") and callable(_test):
        setattr(TestSurvivalRT, _name, lambda self, function=_test: function())
del _name, _test


if __name__ == "__main__":
    unittest.main()
