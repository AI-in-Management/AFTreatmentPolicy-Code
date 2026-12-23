"""Patient-preserving stratification without sklearn's historical shuffle bug.

scikit-learn 1.6.1 permutes its per-group class-count matrix when shuffle=True
without updating the sample-to-group mapping. We use only its public,
unshuffled StratifiedGroupKFold implementation. Randomness is introduced by
renaming stable group codes before those class counts are constructed, so
counts and actual patients can never become detached.

This retains sklearn's greedy stratification heuristic, not a search for an
optimal partition. Perfect balance is not guaranteed for arbitrary groups.
Reference: https://github.com/scikit-learn/scikit-learn/issues/32478
"""

from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.metadata_routing import MetadataRequest
from sklearn.utils.validation import check_consistent_length


class PatientStratifiedGroupKFold(BaseEstimator):
    """Cloneable grouped CV with randomized *group labels*, never group counts.

    Parameters mirror the usual splitter. ``random_state`` is ignored when
    ``shuffle=False``. With shuffling, the supplied RandomState (or the global
    state for None) is copied and is never advanced by split(). Prefer an
    explicit integer seed for replayable experiments. Only equal-priority
    groups have their processing order randomized by sklearn's stable sort.

    Row order does not change patient-to-fold assignments when group labels,
    target labels and their multiplicities are unchanged. Features may contain
    missing values: this splitter never examines feature values.
    """

    def __init__(self, n_splits=5, *, shuffle=False, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def _validate_options(self):
        if isinstance(self.n_splits, (bool, np.bool_)) or not isinstance(self.n_splits, Integral) or self.n_splits < 2:
            raise ValueError("n_splits must be an integer of at least two.")
        if not isinstance(self.shuffle, (bool, np.bool_)):
            raise ValueError("shuffle must be boolean.")

    def get_n_splits(self, X=None, y=None, groups=None):
        self._validate_options()
        return int(self.n_splits)

    def get_metadata_routing(self):
        request = MetadataRequest(owner=type(self).__name__)
        request.split.add_request(param="groups", alias=True)
        return request

    def split(self, X, y, groups):
        self._validate_options()
        if y is None or groups is None:
            raise ValueError("Observed target labels and patient groups are required.")
        target, patients = np.asarray(y), np.asarray(groups)
        if target.ndim != 1 or patients.ndim != 1 or not len(target):
            raise ValueError("Target labels and patient groups must be nonempty one-dimensional arrays.")
        check_consistent_length(target, patients)
        if X is not None:
            check_consistent_length(X, target)
        if pd.isna(target).any() or pd.isna(patients).any():
            raise ValueError("Target labels and patient groups must not contain missing values.")
        if patients.dtype.kind in "biuf" and not np.isfinite(patients).all():
            raise ValueError("Patient groups must not contain infinite identifiers.")
        if patients.dtype.kind in "OUS" and any(isinstance(value, str) and not value.strip() for value in patients):
            raise ValueError("Patient groups must not contain blank identifiers.")
        if type_of_target(target) not in ("binary", "multiclass") or len(np.unique(target)) < 2:
            raise ValueError("Stratification requires at least two discrete target classes.")
        try:
            unique_groups, codes = np.unique(patients, return_inverse=True)
        except TypeError as exc:
            raise ValueError("Patient identifiers must have mutually comparable types.") from exc
        if len(unique_groups) < self.n_splits:
            raise ValueError("There must be at least n_splits distinct patients.")
        if self.shuffle:
            # Copy the RNG state so callers, global NumPy state and repeated
            # invocations are unaffected. No seed search or adaptive retry.
            original_rng = check_random_state(self.random_state)
            rng = np.random.RandomState()
            rng.set_state(original_rng.get_state())
            codes = rng.permutation(len(unique_groups))[codes]
        # shuffle=False is intentional: the library constructs counts and
        # sample mappings from the SAME renamed codes, then never detaches them.
        delegate = StratifiedGroupKFold(n_splits=int(self.n_splits), shuffle=False)
        folds = list(delegate.split(np.zeros((len(target), 1)), target, groups=codes))
        coverage = np.zeros(len(target), dtype=int)
        for train, test in folds:
            if not len(train) or not len(test):
                raise ValueError("Every training and validation fold must contain patients.")
            if np.intersect1d(codes[train], codes[test]).size:
                raise RuntimeError("Patient overlap between training and validation folds.")
            if len(np.unique(target[train])) < 2:
                raise ValueError("A training fold lacks two target classes; classification cannot be fitted safely.")
            coverage[test] += 1
        if not np.all(coverage == 1):
            raise RuntimeError("Each observation must appear in exactly one validation fold.")
        for train, test in folds:
            yield train.copy(), test.copy()
