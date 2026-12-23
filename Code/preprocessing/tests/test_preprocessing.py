from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PREPROCESSING_DIR = Path(__file__).resolve().parents[1]
if str(PREPROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_DIR))

import preprocessing
import preprocessing_helper


class HemodynamicWorseningTests(unittest.TestCase):
    def test_map_drop_greater_than_twenty_percent_counts_as_worsening(self) -> None:
        frame = self._frame(
            map_values=[79.9, 80.0, 80.1, np.nan],
            map_baselines=[100.0, 100.0, 100.0, 100.0],
        )

        result = preprocessing._hemodynamic_worsening_mask(frame)

        self.assertEqual(result.tolist(), [True, False, False, False])

    def test_existing_inotrope_worsening_path_is_preserved(self) -> None:
        frame = self._frame(
            map_values=[90.0, 90.0],
            map_baselines=[100.0, 100.0],
        )
        frame.loc[0, ['norepi', 'norepi_baseline']] = [0.121, 0.1]
        frame.loc[1, ['norepi', 'norepi_baseline']] = [0.12, 0.1]

        result = preprocessing._hemodynamic_worsening_mask(frame)

        self.assertEqual(result.tolist(), [True, False])

    @staticmethod
    def _frame(map_values: list[float], map_baselines: list[float]) -> pd.DataFrame:
        frame = pd.DataFrame({'map': map_values, 'map_baseline': map_baselines})
        for inotrope in ['norepi', 'epi', 'dobu', 'dopa', 'milri']:
            frame[inotrope] = 0.0
            frame[f'{inotrope}_baseline'] = 0.0
        return frame


class HemodynamicStabilityTests(unittest.TestCase):
    def test_absolute_map_threshold_matches_paper(self) -> None:
        self.assertEqual(preprocessing_helper.HEMODYNAMIC_MAP_THRESHOLD, 80.0)

    def test_map_must_be_strictly_higher_than_baseline_below_threshold(self) -> None:
        map_values = pd.Series([79.0, 79.1, 80.0, np.nan])
        map_baselines = pd.Series([79.0, 79.0, 80.0, 70.0])

        result = preprocessing_helper._hemodynamic_map_stability_mask(
            map_values, map_baselines
        )

        self.assertEqual(result.tolist(), [False, True, True, False])

    def test_at_least_two_thirds_is_inclusive(self) -> None:
        fractions = pd.Series([2 / 3 - 1e-9, 2 / 3, 2 / 3 + 1e-9])

        result = preprocessing_helper._at_least_two_thirds(fractions)

        self.assertEqual(result.tolist(), [False, True, True])


class TreatmentWindowBoundaryTests(unittest.TestCase):
    def test_late_amiodarone_window_includes_hour_seventeen(self) -> None:
        times = pd.Series([5.0, 5.001, 17.0, 17.001])
        time_zero = pd.Series([0.0] * len(times))

        result = preprocessing._late_treatment_window_mask(
            times, time_zero, treatment_offset=5.0, outcome_offset=17.0
        )

        self.assertEqual(result.tolist(), [False, True, True, False])

    def test_cardioversion_window_includes_both_endpoints(self) -> None:
        times = pd.Series([-0.001, 0.0, 17.0, 17.001])
        time_zero = pd.Series([0.0] * len(times))

        result = preprocessing._cardioversion_exclusion_window_mask(
            times, time_zero, pre_offset=0.0, outcome_offset=17.0
        )

        self.assertEqual(result.tolist(), [False, True, True, False])


if __name__ == '__main__':
    unittest.main()
