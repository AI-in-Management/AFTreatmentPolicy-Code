"""Repeat the three manuscript perturbations with patient-held-out T-learners."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from external_model_validation import _folds_checked, _parameters
from paper_seed_fits import SEEDS
from study_inputs import patient_fold_labels
from t_figure_models import held_out


def fit_refutations(ns, destination):
    cohort = ns["miiv"]
    x, y, w = cohort["raw_X"], cohort["Y"], cohort["W"]
    rng = np.random.default_rng(9001)
    designs = {"T": (x, y, rng.binomial(1, w.mean(), len(w))),
               "y": (x, rng.binomial(1, y.mean(), len(w)), w),
               "X": (np.column_stack((x, rng.normal(size=x.shape))), y, w)}
    # The reference fits used the same patient split seed in every repetition.
    splits = {}
    for key, (_, _, treatment) in designs.items():
        labels = patient_fold_labels(ns, treatment, count=3, seed=9002)
        folds = _folds_checked(
            [(np.flatnonzero(labels != k), np.flatnonzero(labels == k)) for k in (1, 2, 3)],
            cohort["patient_ids"], treatment)
        splits[key] = (labels, folds)

    destination.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        print(f"Fitting T-learner refutations for seed {seed}", flush=True)
        name = f"seed_{seed:02d}.npz"
        results = {"mimic_ids": cohort["stay_ids"]}
        split_seed = 9001 + seed
        for key, (matrix, outcome, treatment) in designs.items():
            fold, folds = splits[key]
            m0, m1 = held_out(_parameters(ns, split_seed), matrix, {"Y": outcome, "W": treatment}, folds, split_seed)
            results[key] = m1 - m0
            results["fold_" + key] = fold
        with TemporaryDirectory(dir=destination) as tmp:
            stage = Path(tmp)/name
            np.savez_compressed(stage, **results)
            stage.replace(destination/name)
