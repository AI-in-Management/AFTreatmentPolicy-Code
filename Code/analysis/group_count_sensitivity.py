"""Assign benefit groups, check ties and calculate fixed-group effects."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


GROUP_COUNTS = (3, 4, 5)
GROUP_NAMES = {3: ("Tertiles", "T"), 4: ("Quartiles", "Q"), 5: ("Quintiles", "P")}


def _vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional aligned array.")
    return result.copy()


def _array_hash(values):
    array = np.ascontiguousarray(values, dtype="<f8")
    digest = hashlib.sha256(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _groups(tau, group_count, seed, method):
    if method == "bootstrap":
        # Counts describe the original sample, not individual bootstrap draws.
        return np.array_split(np.argsort(tau)[::-1], group_count)
    # Exactly the notebook's make_quantile_groups, with descending display.
    rng = np.random.default_rng(seed)
    order = np.argsort(tau + rng.uniform(0, 1e-10, len(tau)), kind="stable")
    rank_labels = np.ceil(np.arange(1, len(tau) + 1) * group_count / len(tau)).astype(int)
    labels = np.empty(len(tau), dtype=int)
    labels[order] = rank_labels
    # Preserve original row order within groups, including floating-point means.
    return [np.flatnonzero(labels == label) for label in range(group_count, 0, -1)]


def _bootstrap_effects(tau, scores, group_count, seed, n_boot):
    # Resetting to the identical fixed seed reuses identical row draws for all K.
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        boot = rng.integers(0, len(tau), len(tau))
        ordered = np.argsort(tau[boot])[::-1]
        groups = np.array_split(ordered, group_count)
        means.append([float(np.mean(scores[boot][group])) for group in groups])
    means = np.asarray(means, dtype=float)
    # These are the existing survival plot's estimator and uncertainty, unchanged.
    return np.nanmean(means, axis=0), np.nanstd(means, axis=0)


def _ranking_diagnostics(tau, groups):
    """Describe exact ties in existing groups without changing their membership."""
    unique, value_ids, value_counts = np.unique(tau, return_inverse=True, return_counts=True)
    group_ids = np.empty(len(tau), dtype=int)
    for rank, indices in enumerate(groups):
        group_ids[indices] = rank
    first_group = np.full(len(unique), len(groups), dtype=int)
    last_group = np.full(len(unique), -1, dtype=int)
    np.minimum.at(first_group, value_ids, group_ids)
    np.maximum.at(last_group, value_ids, group_ids)
    shared = first_group < last_group
    boundaries = []
    for boundary in range(len(groups) - 1):
        crossing = (first_group <= boundary) & (last_group > boundary)
        boundaries.append(dict(
            after_group_rank=boundary + 1,
            n_tied_prediction_values=int(crossing.sum()),
            n_observations_with_tied_prediction=int(value_counts[crossing].sum()),
        ))
    return {
        "ranking_available": bool(len(unique) > 1),
        "ranking_status": "available" if len(unique) > 1 else "unavailable_constant_predictions",
        "n_unique_predictions": int(len(unique)),
        "shared_prediction_rows": shared[value_ids],
        "boundaries": boundaries,
    }


def _compute_group_count_sensitivity(tau, effect_scores, *, seed, method, n_boot,
                                     treatment=None, reference_qdt=None):
    if method not in {"analytic", "bootstrap"}:
        raise ValueError("method must be 'analytic' or 'bootstrap'.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if (isinstance(n_boot, (bool, np.bool_)) or not isinstance(n_boot, (int, np.integer))
            or n_boot < 2):
        raise ValueError("n_boot must be an integer of at least two.")
    raw_tau = _vector(tau, "tau")
    raw_scores = _vector(effect_scores, "effect_scores")
    if len(raw_tau) != len(raw_scores):
        raise ValueError("Predictions and scores must have identical lengths and row order.")
    raw_treatment = None if treatment is None else _vector(treatment, "treatment")
    if raw_treatment is not None:
        if len(raw_treatment) != len(raw_tau) or not np.isin(raw_treatment, (0, 1)).all():
            raise ValueError("treatment must be an aligned observed binary array.")
    mask = np.isfinite(raw_tau) & np.isfinite(raw_scores)
    if reference_qdt is not None and not mask.all():
        raise ValueError("Reference supplied: joint-finite filtering would change its input cohort.")
    tau, scores = raw_tau[mask], raw_scores[mask]
    treatment = raw_treatment[mask] if raw_treatment is not None else None
    minimum = 16 if method == "bootstrap" else max(GROUP_COUNTS)
    if len(tau) < minimum:
        raise ValueError(f"At least {minimum} joint-finite observations are required.")
    rows, boundary_ties = [], []
    for count in GROUP_COUNTS:
        groups = _groups(tau, count, seed, method)
        diagnostics = _ranking_diagnostics(tau, groups)
        boundary_ties.extend(dict(group_count=count, **boundary)
                             for boundary in diagnostics["boundaries"]
                             if boundary["n_tied_prediction_values"] > 0)
        boot_effects = _bootstrap_effects(tau, scores, count, seed, n_boot) if method == "bootstrap" else None
        for rank, indices in enumerate(groups, 1):
            n = len(indices)
            group_scores = scores[indices]
            sd = float(np.std(group_scores, ddof=1)) if n > 1 else 0.0
            ate = float(np.mean(group_scores))
            se = float(sd / np.sqrt(n)) if n > 1 else np.nan
            if boot_effects is not None:
                ate, se = float(boot_effects[0][rank - 1]), float(boot_effects[1][rank - 1])
            n_treated = int(treatment[indices].sum()) if treatment is not None else None
            n_control = n - n_treated if treatment is not None else None
            rows.append(dict(
                group_count=count, group_rank=rank, group=f"{GROUP_NAMES[count][1]}{rank}",
                n=n, n_valid_scores=n, n_treated=n_treated, n_control=n_control,
                flag_low_support=(n_treated < 10 or n_control < 10) if treatment is not None else None,
                ranking_available=diagnostics["ranking_available"],
                ranking_status=diagnostics["ranking_status"],
                n_unique_predictions=diagnostics["n_unique_predictions"],
                flag_boundary_tie=bool(diagnostics["shared_prediction_rows"][indices].any()),
                n_boundary_tie_observations=int(diagnostics["shared_prediction_rows"][indices].sum()),
                flag_tie_after_group=(rank < count and
                    diagnostics["boundaries"][rank - 1]["n_tied_prediction_values"] > 0),
                mean_predicted_ite=float(np.mean(tau[indices])),
                median_predicted_ite=float(np.median(tau[indices])),
                ate=ate, se=se, ate_se_lo=ate - se, ate_se_hi=ate + se,
                uncertainty_method=method,
            ))
    table = pd.DataFrame(rows)
    if reference_qdt is not None:
        if (not isinstance(reference_qdt, pd.DataFrame) or len(reference_qdt) != 4
                or not {"ate", "se"}.issubset(reference_qdt.columns)):
            raise ValueError("reference_qdt must be a four-row descending-benefit table with ate/se.")
        reference = reference_qdt[["ate", "se"]].to_numpy(dtype=float)
        current = table.loc[table.group_count == 4, ["ate", "se"]].to_numpy(dtype=float)
        if not np.allclose(current, reference, rtol=1e-12, atol=1e-12, equal_nan=True):
            raise ValueError("Four-group effects/SE do not match the original descending paper table.")
        if "n" in reference_qdt and not np.array_equal(
            table.loc[table.group_count == 4, "n"].to_numpy(), reference_qdt["n"].to_numpy()
        ):
            raise ValueError("Four-group sizes do not match the original paper table.")
    provenance = {
        "n_input": len(raw_tau), "n_used": len(tau), "n_excluded_nonfinite": int((~mask).sum()),
        "tau_sha256": _array_hash(raw_tau), "effect_scores_sha256": _array_hash(raw_scores),
        "treatment_sha256": None if raw_treatment is None else _array_hash(raw_treatment),
        "treatment_counts_available": treatment is not None,
        "four_group_reference_verified": reference_qdt is not None,
        "ranking_available": diagnostics["ranking_available"],
        "ranking_status": diagnostics["ranking_status"],
        "n_unique_predictions": diagnostics["n_unique_predictions"],
        "constant_prediction_rule": "all joint-finite predictions exactly equal; no tolerance or clinical threshold",
        "boundary_tie_rule": "identical original predictions assigned to different actual groups",
        "boundary_tie_basis": "original joint-finite sample; not per-bootstrap groups",
        "boundary_ties": boundary_ties,
        "boundary_tie_count_note": "boundary counts may overlap; per-group observation counts count each row once",
    }
    return table, provenance
